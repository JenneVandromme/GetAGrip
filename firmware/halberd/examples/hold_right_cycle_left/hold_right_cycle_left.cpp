// Right finger: held fully closed the whole time (servo actively holds position).
// Left finger, in a loop: open -> closed in 0.8 s, hold closed 10 s, closed -> open in 0.8 s, hold open 3 s.
// Uses the calibration in include/fingers_calibration.h.
//
//   uv run pio run -d firmware/halberd -e hold_right_cycle_left -t upload   # replaces MEGAGRIPPER!
//   uv run pio run -d firmware/halberd -t upload                            # back to the BLE gripper
#include <Arduino.h>
#include <Servo.h>

#include "fingers_calibration.h"

const uint32_t MOVE_MS        = 800;    // open <-> closed (half the clap speed: clap allowed 400 ms)
const uint32_t HOLD_CLOSED_MS = 10000;  // pause when closed
const uint32_t HOLD_OPEN_MS   = 3000;   // pause when open, before the next cycle

Servo left, right;

void writeLeft(float deg) { left.writeMicroseconds(FINGER_ANGLE_TO_US(deg)); }

// Ramp the left finger linearly from `from` to `to` degrees over MOVE_MS.
void moveLeft(float from, float to) {
  uint32_t start = millis();
  for (uint32_t t = 0; t < MOVE_MS; t = millis() - start) {
    writeLeft(from + (to - from) * t / MOVE_MS);
    delay(10);
  }
  writeLeft(to);
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_GREEN, OUTPUT);
  right.attach(RIGHT_SERVO_PIN);
  right.writeMicroseconds(FINGER_ANGLE_TO_US(RIGHT_CLOSED_DEG));  // pulses keep coming: servo holds
  left.attach(LEFT_SERVO_PIN);
  writeLeft(LEFT_OPEN_DEG);
  delay(HOLD_OPEN_MS);
}

void loop() {
  Serial.println("left closing");
  digitalWrite(LED_GREEN, HIGH);
  moveLeft(LEFT_OPEN_DEG, LEFT_CLOSED_DEG);
  delay(HOLD_CLOSED_MS);

  Serial.println("left opening");
  digitalWrite(LED_GREEN, LOW);
  moveLeft(LEFT_CLOSED_DEG, LEFT_OPEN_DEG);
  delay(HOLD_OPEN_MS);
}
