// MEGAGRIPPER Smart Firmware:
//   - Two independently controlled fingers over BLE (Airo Gripper Protocol v1, profile "generic")
//       axis 0 = LEFT finger  (SERVO_1)    0 % = fully open, 100 % = fully closed
//       axis 1 = RIGHT finger (SERVO_2)
//   - Named BLE poses:
//       "open"           : both 0 %
//       "closed"         : both 100 %
//       "cup"            : both 50 % (measured paper cup side-grasp)
//       "lid"            : both 52 % (measured lid pinch)
//       "handshake"      : both 35 % (gentle handshake grip)
//       "release_wiggle" : anti-stick multi-step release flick for paper napkins / doilies
//       "grasp_gentle"   : force-regulated close using pressure sensor (graceful 50 % fallback if absent)
//   - Auto-detected Halberd sensor sleeve (VL53L4CD ToF on Wire1/Wire + analog pressure on PIN_A0):
//       never blocks boot or disables servos when unplugged; streams "tof" (mm) and "pressure" (V) at 20 Hz,
//       and emits AGP GRASPED / RELEASED events automatically.
//   - On-board RGB status LED (LED_R / LED_G / LED_B):
//       breathing blue  = BLE advertising
//       steady cyan     = connected & ready
//       amber           = moving
//       emerald green   = object grasped / force-held
//       breathing pink  = standalone handheld demo mode
//       red flash       = stopped / disconnected
//   - Standalone handheld demo mode (long-press PIN_BUTTON1 >= 1.2 s to toggle; exits automatically on BLE cmd):
//       with ToF: auto-catches object placed between jaws (< 45 mm), short-press releases with wiggle.
//       without ToF: short-press cycles OPEN -> CUP (50 %) -> PINCH (100 %) -> RELEASE WIGGLE -> OPEN.
//   - USB serial tools (115200 baud, compatible with scripts/halberd_calibrate.py):
//       "l <deg>", "r <deg>"  raw servo angle calibration
//       "?"                   print calibration + state
//       "s"                   print live sensor diagnostics
//       "w"                   run release wiggle
//       "m"                   toggle standalone handheld mode

#include <Arduino.h>
#include <Dwenguino.h>
#include <HalberdGripper.h>
#if HALBERD_ENABLE_SENSORS
#include <HalberdGripperSensor.h>
#endif
#include <Servo.h>
#include <string.h>

#ifndef GRIPPER_NAME
#define GRIPPER_NAME "MEGAGRIPPER"
#endif

// Set to 1 only if a Dwengo VL53L4CD ToF + A0 pressure sensor sleeve is physically wired.
// Keeping 0 when sensors are absent avoids I2C boot probing, floating-ADC false GRASPED
// triggers on PIN_A0, and unnecessary 20 Hz BLE sensor traffic during ServoCart moves.
#ifndef HALBERD_ENABLE_SENSORS
#define HALBERD_ENABLE_SENSORS 0
#endif

#include "fingers_calibration.h"   // LEFT/RIGHT_OPEN/CLOSED_DEG, pins, pulse range

// =====================================================================================
// Tunable parameters
// =====================================================================================
const float DEFAULT_SPEED_PCT_S = 100.0f;
const float MAX_SPEED_PCT_S     = 400.0f;
const float GENTLE_SPEED_PCT_S  = 60.0f;

// Sensor channel IDs in the BLE descriptor
const uint8_t SENSOR_ID_TOF      = 0;
const uint8_t SENSOR_ID_PRESSURE = 1;

// Pressure sensor calibration (12-bit ADC: voltage drops as force increases on Dwengo sleeve)
const float ADC_VOLTS_PER_COUNT       = 3.6f / 4095.0f;
const int   PRESSURE_VALID_MIN_ADC    = 400;    // below this at boot => pin likely grounded/unplugged
const int   PRESSURE_VALID_MAX_ADC    = 3950;   // above this at boot => pin floating high/unplugged
const float DEFAULT_EFFORT_PCT        = 40.0f;  // maps to pressure ADC drop target
const int   PRESSURE_DROP_MIN_ADC     = 60;     // 0 % effort -> ~60 ADC counts drop
const int   PRESSURE_DROP_MAX_ADC     = 650;    // 100 % effort -> ~650 ADC counts drop
const int   PRESSURE_DEADBAND_ADC     = 18;
const float PRESSURE_KP_PCT_S         = 0.25f;  // %/s per ADC count error
const uint32_t PRESSURE_SETTLE_MS     = 80;
const uint32_t GENTLE_TIMEOUT_MS      = 4500;

// ToF thresholds for object detection / handheld auto-catch
const uint16_t TOF_GRASP_MAX_MM       = 55;
const uint16_t TOF_CATCH_MAX_MM       = 45;
const uint32_t TOF_CATCH_HOLD_MS      = 300;

// Button debounce / long-press
const uint32_t BTN_DEBOUNCE_MS        = 40;
const uint32_t BTN_LONG_PRESS_MS      = 1200;

// =====================================================================================
// State structures
// =====================================================================================
enum ControlMode : uint8_t {
  MODE_POSITION = 0,
  MODE_RELEASE_WIGGLE,
  MODE_GENTLE_ACQUIRE,
  MODE_GENTLE_HOLD,
};

struct Finger {
  const char* name;
  uint8_t pin;
  float openDeg, closedDeg;
  Servo servo;
  float pos = 0.0f;        // current commanded position, %
  float target = 0.0f;     // target position, %
  float speed = DEFAULT_SPEED_PCT_S;
  bool raw = false;        // raw calibration mode from USB serial
  Finger(const char* n, uint8_t p, float o, float c) : name(n), pin(p), openDeg(o), closedDeg(c) {}
};

// Pending BLE command handoff (Bluefruit task -> loop())
enum PendingKind : uint8_t {
  PEND_NONE = 0,
  PEND_MOVE_AXES,
  PEND_POSE,
  PEND_STOP,
  PEND_DISCONNECT,
};

struct PendingCmd {
  PendingKind kind = PEND_NONE;
  bool hasAxis[2] = {false, false};
  float axisTarget[2] = {0.0f, 0.0f};
  float axisSpeed[2] = {0.0f, 0.0f};
  char poseName[HG_POSE_NAME_LEN + 1] = {0};
};

Finger fingers[2] = {
  {"left",  LEFT_SERVO_PIN,  LEFT_OPEN_DEG,  LEFT_CLOSED_DEG},
  {"right", RIGHT_SERVO_PIN, RIGHT_OPEN_DEG, RIGHT_CLOSED_DEG},
};

HalberdGripper gripper;
#if HALBERD_ENABLE_SENSORS
HalberdGripperSensor sensorsWire(PIN_A0, Wire);
HalberdGripperSensor sensorsWire1(PIN_A0, Wire1);
HalberdGripperSensor* activeSensors = nullptr;
#endif

// Shared BLE -> loop state (protected by taskENTER_CRITICAL)
PendingCmd pending;
volatile float pendingEffortPct = DEFAULT_EFFORT_PCT;
volatile bool  pendingSpeedSet[2] = {false, false};
volatile float pendingSpeedVal[2] = {DEFAULT_SPEED_PCT_S, DEFAULT_SPEED_PCT_S};

// Loop-owned control state
ControlMode mode = MODE_POSITION;
bool bleCommandPending = false;
uint8_t wiggleStep = 0;
uint32_t gentleStartMs = 0;
uint32_t pressureBandSinceMs = 0;
bool inPressureBand = false;
float effortPct = DEFAULT_EFFORT_PCT;

// Sensor state
bool tofConnected = false;
bool pressurePresent = false;
float pressureBaselineAdc = 0.0f;
float pressureSmoothAdc = 0.0f;
int32_t lastTofMm = -1;
bool objectGrasped = false;
uint32_t lastSensorReadMs = 0;

// Standalone handheld demo state
bool standaloneMode = false;
uint8_t standaloneCycleIdx = 0;
uint32_t tofCatchSinceMs = 0;
bool standaloneHolding = false;

// Button state
bool btnLastRaw = HIGH;
bool btnStable = HIGH;
uint32_t btnChangedMs = 0;
uint32_t btnPressedMs = 0;
bool btnLongHandled = false;

// LED flash timer (e.g. red flash on STOP/disconnect)
uint32_t redFlashUntilMs = 0;
uint32_t lastLoopMs = 0;

// =====================================================================================
// Helpers
// =====================================================================================
void writeAngle(Finger& f, float deg) {
  deg = constrain(deg, 0.0f, 180.0f);
  f.servo.writeMicroseconds(FINGER_ANGLE_TO_US(deg));
}

float percentToAngle(const Finger& f, float pct) {
  return f.openDeg + (f.closedDeg - f.openDeg) * pct / 100.0f;
}

int targetPressureDropAdc() {
  float frac = constrain(effortPct, 0.0f, 100.0f) / 100.0f;
  return (int)(PRESSURE_DROP_MIN_ADC + frac * (PRESSURE_DROP_MAX_ADC - PRESSURE_DROP_MIN_ADC));
}

void setTargets(float leftPct, float rightPct, float speedPctS = -1.0f) {
  fingers[0].raw = false;
  fingers[1].raw = false;
  fingers[0].target = constrain(leftPct, 0.0f, 100.0f);
  fingers[1].target = constrain(rightPct, 0.0f, 100.0f);
  if (speedPctS > 0.0f) {
    float s = min(speedPctS, MAX_SPEED_PCT_S);
    fingers[0].speed = s;
    fingers[1].speed = s;
  }
}

bool fingersAtTarget(float tol = 0.5f) {
  return fabsf(fingers[0].pos - fingers[0].target) <= tol &&
         fabsf(fingers[1].pos - fingers[1].target) <= tol;
}

void startReleaseWiggle(bool fromBle) {
  mode = MODE_RELEASE_WIGGLE;
  wiggleStep = 0;
  bleCommandPending = fromBle;
  // Step 0: open right slightly first (breaks static adhesion on paper napkins / doilies)
  fingers[0].raw = false;
  fingers[1].raw = false;
  fingers[1].speed = MAX_SPEED_PCT_S;
  fingers[1].target = 10.0f;
  fingers[0].speed = MAX_SPEED_PCT_S;
  fingers[0].target = min(fingers[0].pos, 85.0f);
}

void startGentleGrasp(bool fromBle, uint32_t now) {
  bleCommandPending = fromBle;
  fingers[0].raw = false;
  fingers[1].raw = false;
  if (!pressurePresent) {
    // Graceful fallback without pressure sleeve: smooth cup-width close
    mode = MODE_POSITION;
    setTargets(50.0f, 50.0f, GENTLE_SPEED_PCT_S);
    return;
  }
  mode = MODE_GENTLE_ACQUIRE;
  gentleStartMs = now;
  inPressureBand = false;
  pressureBandSinceMs = now;
}

void freezeBoth() {
  mode = MODE_POSITION;
  fingers[0].target = fingers[0].pos;
  fingers[1].target = fingers[1].pos;
  bleCommandPending = false;
}

// =====================================================================================
// RGB Status LED
// =====================================================================================
void setRgb(uint8_t r, uint8_t g, uint8_t b) {
  analogWrite(LED_R, r);
  analogWrite(LED_G, g);
  analogWrite(LED_B, b);
}

void updateStatusLed(uint32_t now, bool moving) {
  if (now < redFlashUntilMs) {
    setRgb(180, 0, 0);
    return;
  }
  if (standaloneMode) {
    if (objectGrasped || standaloneHolding) {
      setRgb(0, 140, 50);  // emerald-teal when holding in handheld mode
    } else {
      uint8_t pulse = (uint8_t)(25 + 65 * (0.5f + 0.5f * sinf(now * 0.004f)));
      setRgb(pulse, 0, pulse);  // breathing magenta = standalone reflex mode
    }
    return;
  }
  if (!gripper.isConnected()) {
    uint8_t pulse = (uint8_t)(12 + 55 * (0.5f + 0.5f * sinf(now * 0.003f)));
    setRgb(0, 0, pulse);  // slow breathing blue = BLE advertising
    return;
  }
  if (moving) {
    setRgb(140, 80, 0);   // amber = actively moving
    return;
  }
  if (mode == MODE_GENTLE_HOLD) {
    uint8_t g = (uint8_t)(80 + 70 * (0.5f + 0.5f * sinf(now * 0.006f)));
    setRgb(0, g, 45);     // pulsing green-cyan = active pressure hold
    return;
  }
  if (objectGrasped) {
    setRgb(0, 160, 20);   // solid emerald green = object grasped
    return;
  }
  setRgb(0, 45, 70);      // calm cyan = BLE connected & ready
}

// =====================================================================================
// Sensor sampling & grasp inference
// =====================================================================================
void initSensors() {
#if !HALBERD_ENABLE_SENSORS
  tofConnected = false;
  pressurePresent = false;
  objectGrasped = false;
  Serial.println("Sensors: disabled (HALBERD_ENABLE_SENSORS=0; pure servo + poses mode).");
  return;
#else
  // Active floating-pin check on PIN_A0 before trusting analog readings:
  // an unconnected pin swings nearly rail-to-rail between internal pulldown and pullup.
  analogReadResolution(12);
  pinMode(PIN_A0, INPUT_PULLDOWN);
  delay(2);
  int adcLow = analogRead(PIN_A0);
  pinMode(PIN_A0, INPUT_PULLUP);
  delay(2);
  int adcHigh = analogRead(PIN_A0);
  pinMode(PIN_A0, INPUT);
  delay(2);
  bool pinFloating = (adcLow < 120 && adcHigh > 3950);

  sensorsWire1.setDebugOutput(false);
  sensorsWire1.setRangeTimingMs(30, 0);
  sensorsWire1.setDistanceOffsetMm(-3);

  sensorsWire.setDebugOutput(false);
  sensorsWire.setRangeTimingMs(30, 0);
  sensorsWire.setDistanceOffsetMm(-3);

  if (sensorsWire1.begin()) {
    activeSensors = &sensorsWire1;
    tofConnected = true;
    Serial.println("Sensors: VL53L4CD ToF detected on Wire1.");
  } else if (sensorsWire.begin()) {
    activeSensors = &sensorsWire;
    tofConnected = true;
    Serial.println("Sensors: VL53L4CD ToF detected on Wire.");
  } else {
    activeSensors = &sensorsWire;  // still usable for analogRead(PIN_A0)
    tofConnected = false;
    Serial.println("Sensors: VL53L4CD ToF not attached (servos remain enabled).");
  }

  // Baseline pressure ADC with jaws open (16-sample average)
  uint32_t sum = 0;
  for (int i = 0; i < 16; i++) {
    sum += activeSensors->readPressureRaw();
    delay(2);
  }
  pressureBaselineAdc = sum / 16.0f;
  pressureSmoothAdc = pressureBaselineAdc;
  // Detect whether a real pressure divider is present on A0 (not floating or rail-stuck)
  pressurePresent = !pinFloating &&
                    (pressureBaselineAdc >= PRESSURE_VALID_MIN_ADC &&
                     pressureBaselineAdc <= PRESSURE_VALID_MAX_ADC);
  Serial.print("Sensors: pressure A0 baseline=");
  Serial.print(pressureBaselineAdc, 1);
  Serial.print(" ADC (");
  Serial.print(pressurePresent ? "active" : (pinFloating ? "floating/absent" : "not detected"));
  Serial.println(")");
#endif
}

void pollSensors(uint32_t now) {
#if !HALBERD_ENABLE_SENSORS
  (void)now;
  return;
#else
  if (now - lastSensorReadMs < 20) return;  // ~50 Hz internal sampling
  lastSensorReadMs = now;

  if (activeSensors != nullptr) {
    uint16_t rawAdc = activeSensors->readPressureRaw();
    pressureSmoothAdc = 0.75f * pressureSmoothAdc + 0.25f * (float)rawAdc;
    gripper.reportSensor(SENSOR_ID_PRESSURE, pressureSmoothAdc * ADC_VOLTS_PER_COUNT);

    if (tofConnected) {
      uint16_t distMm = 0;
      if (activeSensors->readDistance(distMm)) {
        lastTofMm = (int32_t)distMm;
        gripper.reportSensor(SENSOR_ID_TOF, (float)distMm);
      }
    } else {
      gripper.reportSensor(SENSOR_ID_TOF, -1.0f);
    }
  }

  // Infer grasp state from pressure drop or ToF proximity between partially closed jaws
  bool closedEnough = (fingers[0].pos > 15.0f || fingers[1].pos > 15.0f);
  bool pressureHit = pressurePresent && ((pressureBaselineAdc - pressureSmoothAdc) >= (float)PRESSURE_DROP_MIN_ADC);
  bool tofHit = tofConnected && (lastTofMm >= 0) && (lastTofMm <= TOF_GRASP_MAX_MM) && closedEnough;
  objectGrasped = pressureHit || tofHit || (mode == MODE_GENTLE_HOLD);
  gripper.setGrasped(objectGrasped);
#endif
}

// =====================================================================================
// Standalone handheld demo mode (PIN_BUTTON1)
// =====================================================================================
void updateButtonAndStandalone(uint32_t now) {
  bool raw = digitalRead(PIN_BUTTON1);
  if (raw != btnLastRaw) {
    btnLastRaw = raw;
    btnChangedMs = now;
  }
  if (now - btnChangedMs >= BTN_DEBOUNCE_MS) {
    if (raw != btnStable) {
      btnStable = raw;
      if (btnStable == LOW) {
        btnPressedMs = now;
        btnLongHandled = false;
      } else if (!btnLongHandled) {
        // Short press released
        if (standaloneMode) {
          if (tofConnected && standaloneHolding) {
            standaloneHolding = false;
            startReleaseWiggle(false);
            Serial.println("[Standalone] Release wiggle.");
          } else if (!tofConnected) {
            standaloneCycleIdx = (standaloneCycleIdx + 1) % 4;
            if (standaloneCycleIdx == 0) {
              startReleaseWiggle(false);
              Serial.println("[Standalone] Step 0: anti-stick release -> OPEN");
            } else if (standaloneCycleIdx == 1) {
              mode = MODE_POSITION;
              setTargets(50.0f, 50.0f, 120.0f);
              Serial.println("[Standalone] Step 1: CUP grip (50 %)");
            } else if (standaloneCycleIdx == 2) {
              mode = MODE_POSITION;
              setTargets(100.0f, 100.0f, 120.0f);
              Serial.println("[Standalone] Step 2: PINCH (100 %)");
            } else {
              mode = MODE_POSITION;
              setTargets(35.0f, 35.0f, 100.0f);
              Serial.println("[Standalone] Step 3: HANDSHAKE (35 %)");
            }
          }
        }
      }
    } else if (btnStable == LOW && !btnLongHandled && (now - btnPressedMs >= BTN_LONG_PRESS_MS)) {
      btnLongHandled = true;
      standaloneMode = !standaloneMode;
      standaloneHolding = false;
      standaloneCycleIdx = 0;
      tofCatchSinceMs = 0;
      if (standaloneMode) {
        mode = MODE_POSITION;
        setTargets(0.0f, 0.0f, 150.0f);
        Serial.println("[Standalone] Reflex demo mode ON.");
      } else {
        freezeBoth();
        Serial.println("[Standalone] Reflex demo mode OFF.");
      }
    }
  }

  // Automatic object-catch reflex when ToF is connected in standalone mode
  if (standaloneMode && tofConnected && !standaloneHolding && mode == MODE_POSITION &&
      fingers[0].pos < 10.0f && fingers[1].pos < 10.0f) {
    if (lastTofMm > 0 && lastTofMm <= TOF_CATCH_MAX_MM) {
      if (tofCatchSinceMs == 0) {
        tofCatchSinceMs = now;
      } else if (now - tofCatchSinceMs >= TOF_CATCH_HOLD_MS) {
        standaloneHolding = true;
        tofCatchSinceMs = 0;
        startGentleGrasp(false, now);
        Serial.println("[Standalone] Object detected by ToF -> gentle auto-catch!");
      }
    } else {
      tofCatchSinceMs = 0;
    }
  }
}

// =====================================================================================
// USB Serial CLI (preserves halberd_calibrate.py protocol: l/r/?)
// =====================================================================================
void handleSerial(uint32_t now) {
  static char buf[32];
  static uint8_t n = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c != '\n' && c != '\r') {
      if (n < sizeof(buf) - 1) buf[n++] = c;
      continue;
    }
    buf[n] = '\0';
    n = 0;
    if (buf[0] == 'l' || buf[0] == 'r') {
      Finger& f = fingers[buf[0] == 'l' ? 0 : 1];
      float deg = constrain(atof(buf + 1), 0.0f, 180.0f);
      mode = MODE_POSITION;
      standaloneMode = false;
      f.raw = true;
      writeAngle(f, deg);
      Serial.print(f.name); Serial.print(" raw angle "); Serial.println(deg, 1);
    } else if (buf[0] == '?') {
      for (Finger& f : fingers) {
        Serial.print(f.name); Serial.print(": open "); Serial.print(f.openDeg, 1);
        Serial.print(" deg, closed "); Serial.print(f.closedDeg, 1);
        Serial.print(" deg, now "); Serial.print(f.pos, 1); Serial.println(" %");
      }
    } else if (buf[0] == 's') {
      Serial.print("sensors: tof=");
      if (tofConnected) { Serial.print(lastTofMm); Serial.print("mm"); }
      else { Serial.print("none"); }
      Serial.print(" pressure=");
      Serial.print(pressureSmoothAdc * ADC_VOLTS_PER_COUNT, 3);
      Serial.print("V (adc="); Serial.print(pressureSmoothAdc, 0);
      Serial.print(", base="); Serial.print(pressureBaselineAdc, 0);
      Serial.print(pressurePresent ? ", active" : ", absent");
      Serial.print(") grasped="); Serial.print(objectGrasped ? "YES" : "no");
      Serial.print(" mode="); Serial.println((int)mode);
    } else if (buf[0] == 'w') {
      standaloneMode = false;
      startReleaseWiggle(false);
      Serial.println("running anti-stick release wiggle...");
    } else if (buf[0] == 'm') {
      standaloneMode = !standaloneMode;
      Serial.print("standalone mode: "); Serial.println(standaloneMode ? "ON" : "OFF");
      if (standaloneMode) setTargets(0.0f, 0.0f, 150.0f);
    } else if (buf[0] == 'g') {
      standaloneMode = false;
      startGentleGrasp(false, now);
      Serial.println("running gentle grasp...");
    }
  }
}

// =====================================================================================
// Apply queued BLE requests safely on loop() thread
// =====================================================================================
void applyPendingBle(uint32_t now) {
  PendingCmd cmd;
  bool spdFlag[2];
  float spdVal[2];
  float eff;

  taskENTER_CRITICAL();
  cmd = pending;
  pending.kind = PEND_NONE;
  pending.hasAxis[0] = false;
  pending.hasAxis[1] = false;
  spdFlag[0] = pendingSpeedSet[0];
  spdFlag[1] = pendingSpeedSet[1];
  spdVal[0] = pendingSpeedVal[0];
  spdVal[1] = pendingSpeedVal[1];
  pendingSpeedSet[0] = false;
  pendingSpeedSet[1] = false;
  eff = pendingEffortPct;
  taskEXIT_CRITICAL();

  effortPct = constrain(eff, 0.0f, 100.0f);
  for (uint8_t i = 0; i < 2; i++) {
    if (spdFlag[i] && spdVal[i] > 0.0f) {
      fingers[i].speed = min(spdVal[i], MAX_SPEED_PCT_S);
    }
  }

  if (cmd.kind == PEND_NONE) return;

  // Any BLE action takes control away from standalone handheld mode
  standaloneMode = false;
  standaloneHolding = false;

  if (cmd.kind == PEND_STOP || cmd.kind == PEND_DISCONNECT) {
    freezeBoth();
    redFlashUntilMs = now + 450;
    return;
  }

  if (cmd.kind == PEND_MOVE_AXES) {
    mode = MODE_POSITION;
    for (uint8_t i = 0; i < 2; i++) {
      if (cmd.hasAxis[i]) {
        fingers[i].raw = false;
        fingers[i].target = constrain(cmd.axisTarget[i], 0.0f, 100.0f);
        if (cmd.axisSpeed[i] > 0.0f) {
          fingers[i].speed = min(cmd.axisSpeed[i], MAX_SPEED_PCT_S);
        }
      }
    }
    bleCommandPending = true;
    return;
  }

  if (cmd.kind == PEND_POSE) {
    if (strcmp(cmd.poseName, "release_wiggle") == 0) {
      startReleaseWiggle(true);
    } else if (strcmp(cmd.poseName, "grasp_gentle") == 0) {
      startGentleGrasp(true, now);
    } else if (strcmp(cmd.poseName, "open") == 0) {
      mode = MODE_POSITION;
      setTargets(0.0f, 0.0f);
      bleCommandPending = true;
    } else if (strcmp(cmd.poseName, "closed") == 0) {
      mode = MODE_POSITION;
      setTargets(100.0f, 100.0f);
      bleCommandPending = true;
    } else if (strcmp(cmd.poseName, "cup") == 0) {
      mode = MODE_POSITION;
      setTargets(50.0f, 50.0f);
      bleCommandPending = true;
    } else if (strcmp(cmd.poseName, "lid") == 0) {
      mode = MODE_POSITION;
      setTargets(52.0f, 52.0f);
      bleCommandPending = true;
    } else if (strcmp(cmd.poseName, "handshake") == 0) {
      mode = MODE_POSITION;
      setTargets(35.0f, 35.0f, 80.0f);
      bleCommandPending = true;
    }
  }
}

// =====================================================================================
// Control step
// =====================================================================================
bool stepMotion(uint32_t now, float dt) {
  bool moving = false;

  if (mode == MODE_GENTLE_ACQUIRE || mode == MODE_GENTLE_HOLD) {
    float drop = pressureBaselineAdc - pressureSmoothAdc;
    float err = (float)targetPressureDropAdc() - drop;  // > 0 means need MORE squeeze

    if (fabsf(err) <= (float)PRESSURE_DEADBAND_ADC) {
      if (!inPressureBand) {
        inPressureBand = true;
        pressureBandSinceMs = now;
      }
      if (mode == MODE_GENTLE_ACQUIRE && (now - pressureBandSinceMs) >= PRESSURE_SETTLE_MS) {
        mode = MODE_GENTLE_HOLD;
        if (bleCommandPending) {
          bleCommandPending = false;
          gripper.commandDone();
        }
      }
    } else {
      inPressureBand = false;
      float vel = constrain(err * PRESSURE_KP_PCT_S, -GENTLE_SPEED_PCT_S, GENTLE_SPEED_PCT_S);
      float delta = vel * dt;
      for (uint8_t i = 0; i < 2; i++) {
        float prev = fingers[i].pos;
        fingers[i].pos = constrain(fingers[i].pos + delta, 0.0f, 100.0f);
        fingers[i].target = fingers[i].pos;
        if (fabsf(fingers[i].pos - prev) > 1e-4f) moving = true;
      }
    }

    if (mode == MODE_GENTLE_ACQUIRE) {
      bool maxed = (fingers[0].pos >= 99.5f && fingers[1].pos >= 99.5f);
      if (maxed || (now - gentleStartMs) >= GENTLE_TIMEOUT_MS) {
        mode = MODE_POSITION;
        if (bleCommandPending) {
          bleCommandPending = false;
          gripper.commandDone();
        }
      }
    }
  } else {
    // Standard linear ramp for MODE_POSITION and MODE_RELEASE_WIGGLE
    for (uint8_t i = 0; i < 2; i++) {
      Finger& f = fingers[i];
      float step = f.speed * dt;
      float err = f.target - f.pos;
      if (fabsf(err) > step) {
        f.pos += (err > 0.0f) ? step : -step;
        moving = true;
      } else {
        f.pos = f.target;
      }
    }

    if (mode == MODE_RELEASE_WIGGLE && fingersAtTarget(0.5f)) {
      wiggleStep++;
      if (wiggleStep == 1) {
        // Step 1: open left completely while right clears
        fingers[0].speed = MAX_SPEED_PCT_S;
        fingers[0].target = 0.0f;
        fingers[1].speed = MAX_SPEED_PCT_S;
        fingers[1].target = 0.0f;
        moving = true;
      } else if (wiggleStep == 2) {
        // Step 2: crisp flick of right finger to shake off any stuck napkin/lid
        fingers[1].speed = MAX_SPEED_PCT_S;
        fingers[1].target = 45.0f;
        moving = true;
      } else if (wiggleStep == 3) {
        // Step 3: snap right back to fully open
        fingers[1].speed = MAX_SPEED_PCT_S;
        fingers[1].target = 0.0f;
        moving = true;
      } else {
        mode = MODE_POSITION;
        fingers[0].speed = DEFAULT_SPEED_PCT_S;
        fingers[1].speed = DEFAULT_SPEED_PCT_S;
        if (bleCommandPending) {
          bleCommandPending = false;
          gripper.commandDone();
        }
      }
    } else if (mode == MODE_POSITION && bleCommandPending && fingersAtTarget(0.5f)) {
      bleCommandPending = false;
      gripper.commandDone();
    }
  }

  for (uint8_t i = 0; i < 2; i++) {
    if (!fingers[i].raw) {
      writeAngle(fingers[i], percentToAngle(fingers[i], fingers[i].pos));
    }
    gripper.reportPosition(i, fingers[i].pos);
  }
  return moving;
}

// =====================================================================================
// Arduino setup / loop
// =====================================================================================
void setup() {
  initDwenguino();
  Serial.begin(115200);

  pinMode(LED_R, OUTPUT);
  pinMode(LED_G, OUTPUT);
  pinMode(LED_B, OUTPUT);
  pinMode(PIN_BUTTON1, INPUT_PULLUP);
  setRgb(0, 0, 40);

  initSensors();

  for (uint8_t i = 0; i < 2; i++) {
    Finger& f = fingers[i];
    f.servo.attach(f.pin, PULSE_MIN_US, PULSE_MAX_US);
    writeAngle(f, percentToAngle(f, f.pos));
    gripper.configureAxis(i, 0.0f, 100.0f, MAX_SPEED_PCT_S);
  }
  gripper.setProfile("generic");
  gripper.setAutoCompleteMotion(false);

  const float openPose[]      = {  0.0f,   0.0f};
  const float closedPose[]    = {100.0f, 100.0f};
  const float cupPose[]       = { 50.0f,  50.0f};
  const float lidPose[]       = { 52.0f,  52.0f};
  const float handshakePose[] = { 35.0f,  35.0f};
  gripper.definePose("open",           openPose);
  gripper.definePose("closed",         closedPose);
  gripper.definePose("cup",            cupPose);
  gripper.definePose("lid",            lidPose);
  gripper.definePose("handshake",      handshakePose);
  gripper.definePose("release_wiggle", openPose);
  gripper.definePose("grasp_gentle",   cupPose);

#if HALBERD_ENABLE_SENSORS
  gripper.configureSensor(SENSOR_ID_TOF,      "tof",      "mm", -1.0f, 1200.0f);
  gripper.configureSensor(SENSOR_ID_PRESSURE, "pressure", "V",   0.0f,    3.6f);
  gripper.setSensorNotifyInterval(50);  // 20 Hz
#endif

  gripper.onMove([](uint8_t axis, float target, float speed) {
    if (axis > 1) return;
    taskENTER_CRITICAL();
    if (pending.kind != PEND_MOVE_AXES) {
      pending.hasAxis[0] = false;
      pending.hasAxis[1] = false;
    }
    pending.kind = PEND_MOVE_AXES;
    pending.hasAxis[axis] = true;
    pending.axisTarget[axis] = target;
    pending.axisSpeed[axis] = speed;
    taskEXIT_CRITICAL();
  });

  gripper.onOpen([]() {
    taskENTER_CRITICAL();
    pending.kind = PEND_POSE;
    strncpy(pending.poseName, "open", HG_POSE_NAME_LEN);
    pending.poseName[HG_POSE_NAME_LEN] = '\0';
    taskEXIT_CRITICAL();
  });

  gripper.onClose([]() {
    taskENTER_CRITICAL();
    pending.kind = PEND_POSE;
    strncpy(pending.poseName, "closed", HG_POSE_NAME_LEN);
    pending.poseName[HG_POSE_NAME_LEN] = '\0';
    taskEXIT_CRITICAL();
  });

  gripper.onPose([](const char* name) {
    taskENTER_CRITICAL();
    pending.kind = PEND_POSE;
    strncpy(pending.poseName, name, HG_POSE_NAME_LEN);
    pending.poseName[HG_POSE_NAME_LEN] = '\0';
    taskEXIT_CRITICAL();
  });

  gripper.onSetSpeed([](uint8_t axis, float speed) {
    if (axis > 1 || speed <= 0.0f) return;
    taskENTER_CRITICAL();
    pendingSpeedSet[axis] = true;
    pendingSpeedVal[axis] = speed;
    taskEXIT_CRITICAL();
  });

  gripper.onSetEffort([](uint8_t axis, float effort) {
    (void)axis;
    taskENTER_CRITICAL();
    pendingEffortPct = effort;
    taskEXIT_CRITICAL();
  });

  gripper.onStop([]() {
    taskENTER_CRITICAL();
    pending.kind = PEND_STOP;
    taskEXIT_CRITICAL();
  });

  gripper.onDisconnect([]() {
    taskENTER_CRITICAL();
    pending.kind = PEND_DISCONNECT;
    taskEXIT_CRITICAL();
  });

  gripper.begin(GRIPPER_NAME);
  Serial.println("MEGAGRIPPER Smart Firmware advertising as " GRIPPER_NAME);
  lastLoopMs = millis();
}

void loop() {
  uint32_t now = millis();
  float dt = (now - lastLoopMs) / 1000.0f;
  if (dt < 0.0f) dt = 0.0f;
  lastLoopMs = now;

  handleSerial(now);
  applyPendingBle(now);
  pollSensors(now);
  updateButtonAndStandalone(now);

  bool moving = stepMotion(now, dt);
  gripper.setMoving(moving);
  updateStatusLed(now, moving);
  gripper.update();
  delay(10);
}
