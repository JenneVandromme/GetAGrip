// MEGAGRIPPER firmware: two independently controlled fingers over BLE (Airo Gripper Protocol).
//
//   axis 0 = LEFT finger  (servo on SERVO_1)    0 % = fully open, 100 % = fully closed
//   axis 1 = RIGHT finger (servo on SERVO_2)
//   poses: "open" (both 0 %), "closed" (both 100 %)
//
// Python side: robot/halberd_gripper.py  (HalberdFingers.close_left(), .set_right(40), ...)
// Calibrate:   uv run python scripts/halberd_calibrate.py, then edit include/fingers_calibration.h, re-flash.
// Based on Dwengo's HalberdGripper "parallel_gripper_servo" example (dwengo_nrf52_core 1.0.1).
#include <Arduino.h>
#include <Dwenguino.h>
#include <HalberdGripper.h>
#include <Servo.h>

// The name the PC connects to. Set in platformio.ini (build_flags).
#ifndef GRIPPER_NAME
#define GRIPPER_NAME "MEGAGRIPPER"
#endif

#include "fingers_calibration.h"   // LEFT/RIGHT_OPEN/CLOSED_DEG, pins, pulse range: edit there

// =====================================================================================
// Finger speed in % of full travel per second (100 = open->closed in 1 s).
// DEFAULT is used until the PC calls set_speed(); MAX caps what the PC may ask for.
const float DEFAULT_SPEED_PCT_S = 100.0f;
const float MAX_SPEED_PCT_S     = 400.0f;
// =====================================================================================

struct Finger {
  const char* name;
  uint8_t pin;
  float openDeg, closedDeg;
  Servo servo;
  float pos = 0.0f;        // current commanded position, %
  float target = 0.0f;     // where it is heading, %
  float speed = DEFAULT_SPEED_PCT_S;
  bool raw = false;        // calibration mode: servo held at a raw angle from USB serial
  Finger(const char* n, uint8_t p, float o, float c) : name(n), pin(p), openDeg(o), closedDeg(c) {}
};

Finger fingers[2] = {
  {"left",  LEFT_SERVO_PIN,  LEFT_OPEN_DEG,  LEFT_CLOSED_DEG},
  {"right", RIGHT_SERVO_PIN, RIGHT_OPEN_DEG, RIGHT_CLOSED_DEG},
};

HalberdGripper gripper;
uint32_t lastMs = 0;

void writeAngle(Finger& f, float deg) {
  deg = constrain(deg, 0.0f, 180.0f);
  f.servo.writeMicroseconds(FINGER_ANGLE_TO_US(deg));
}

float percentToAngle(const Finger& f, float pct) {
  return f.openDeg + (f.closedDeg - f.openDeg) * pct / 100.0f;
}

// USB serial calibration commands (scripts/halberd_calibrate.py sends these):
//   "l 40"  left servo to raw angle 40     "r 120"  right servo to raw angle 120
//   "?"     print calibration             (any BLE move of a finger leaves raw mode)
void handleSerial() {
  static char buf[24];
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
      f.raw = true;
      writeAngle(f, deg);
      Serial.print(f.name); Serial.print(" raw angle "); Serial.println(deg, 1);
    } else if (buf[0] == '?') {
      for (Finger& f : fingers) {
        Serial.print(f.name); Serial.print(": open "); Serial.print(f.openDeg, 1);
        Serial.print(" deg, closed "); Serial.print(f.closedDeg, 1);
        Serial.print(" deg, now "); Serial.print(f.pos, 1); Serial.println(" %");
      }
    }
  }
}

void setup() {
  initDwenguino();
  Serial.begin(115200);

  for (uint8_t i = 0; i < 2; i++) {
    Finger& f = fingers[i];
    f.servo.attach(f.pin, PULSE_MIN_US, PULSE_MAX_US);
    writeAngle(f, percentToAngle(f, f.pos));          // start fully open
    gripper.configureAxis(i, 0.0f, 100.0f, MAX_SPEED_PCT_S);
  }
  gripper.setProfile("generic");                      // two independent axes, not one width

  float openPose[] = {0.0f, 0.0f};
  float closedPose[] = {100.0f, 100.0f};
  gripper.definePose("open", openPose);
  gripper.definePose("closed", closedPose);

  // Called once per axis for MOVE_AXES and for poses.
  gripper.onMove([](uint8_t axis, float target, float speed) {
    if (axis > 1) return;
    fingers[axis].raw = false;
    fingers[axis].target = constrain(target, 0.0f, 100.0f);
    if (speed > 0.0f) fingers[axis].speed = min(speed, MAX_SPEED_PCT_S);
  });
  gripper.onSetSpeed([](uint8_t axis, float speed) {
    if (axis <= 1 && speed > 0.0f) fingers[axis].speed = min(speed, MAX_SPEED_PCT_S);
  });
  // STOP or losing the connection: freeze both fingers where they are.
  gripper.onStop([]() { for (Finger& f : fingers) f.target = f.pos; });
  gripper.onDisconnect([]() { for (Finger& f : fingers) f.target = f.pos; });

  gripper.begin(GRIPPER_NAME);
  Serial.println("HalberdGripper advertising as " GRIPPER_NAME);
  lastMs = millis();
}

void loop() {
  uint32_t now = millis();
  float dt = (now - lastMs) / 1000.0f;
  lastMs = now;

  handleSerial();

  bool moving = false;
  for (uint8_t i = 0; i < 2; i++) {
    Finger& f = fingers[i];
    float step = f.speed * dt;
    float err = f.target - f.pos;
    if (fabsf(err) > step) {
      f.pos += (err > 0) ? step : -step;
      moving = true;
    } else {
      f.pos = f.target;
    }
    if (!f.raw) writeAngle(f, percentToAngle(f, f.pos));
    gripper.reportPosition(i, f.pos);                 // DONE fires when every target is reached
  }
  gripper.setMoving(moving);
  gripper.update();                                   // keeps the BLE link alive
  delay(10);
}
