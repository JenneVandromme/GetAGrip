// Servo test: SERVO_1 sweeps for 20 s, then SERVO_2 sweeps for 20 s, repeat forever.
// The idle servo is detached (no pulses -> goes limp, no holding torque).
//
//   uv run pio run -d firmware/halberd -e servo_test -t upload
//   uv run pio device monitor -d firmware/halberd -e servo_test
//
// Wiring: servo plugs on the SERVO 1 and SERVO 2 rows of the 4x3 header on the board edge,
// brown -> Gnd (outer edge), red -> 5V (middle), orange/yellow -> PWM (inner). See docs/HALBERD.md.
// Back to the gripper firmware afterwards:  uv run pio run -d firmware/halberd -t upload
#include <Arduino.h>
#include <Servo.h>

const uint8_t SERVO_PINS[] = {SERVO_1, SERVO_2};
const uint8_t LEDS[] = {LED_RED, LED_BLUE};        // red = servo 1 active, blue = servo 2 active
const uint32_t TURN_MS = 20000;                    // each servo's turn
const uint32_t SWEEP_MS = 2000;                    // one full back-and-forth
const int ANGLE_MIN = 0, ANGLE_MAX = 180;
// Pulse range (us) mapped to ANGLE_MIN..ANGLE_MAX. 900-2100 is Dwengo's conservative default for the
// kit's FS90MG; widen to 500-2500 for the full ~180 deg once you know nothing hits an end stop.
const int PULSE_MIN_US = 900, PULSE_MAX_US = 2100;

Servo servo;
int active = -1;

void setup() {
  Serial.begin(115200);
  for (uint8_t led : LEDS) pinMode(led, OUTPUT);
}

void loop() {
  uint32_t now = millis();
  int turn = (now / TURN_MS) % 2;
  if (turn != active) {                            // switch servos
    servo.detach();
    if (active >= 0) digitalWrite(LEDS[active], LOW);
    active = turn;
    servo.attach(SERVO_PINS[active], PULSE_MIN_US, PULSE_MAX_US);
    digitalWrite(LEDS[active], HIGH);
    Serial.print("Servo ");
    Serial.print(active + 1);
    Serial.println(" sweeping for 20 s");
  }
  // Triangle wave: MIN -> MAX -> MIN every SWEEP_MS.
  uint32_t t = now % SWEEP_MS;
  uint32_t half = SWEEP_MS / 2;
  int angle = t < half ? map(t, 0, half, ANGLE_MIN, ANGLE_MAX) : map(t, half, SWEEP_MS, ANGLE_MAX, ANGLE_MIN);
  servo.write(angle);
  delay(10);
}
