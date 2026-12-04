// Finger calibration for our two-finger Halberd gripper (MEGAGRIPPER).
// Used by src/main.cpp (BLE gripper firmware); include it in any sketch that drives the fingers.
// Edit HERE only, then re-flash (uv run pio run -d firmware/halberd -t upload).
// Find angles with: uv run python scripts/halberd_calibrate.py
#pragma once
#include <Arduino.h>

// =====================================================================================
// CALIBRATION: tune per finger
// Servo angle (0..180, on the pulse scale below) at which the finger is FULLY OPEN (0 %)
// and FULLY CLOSED (100 %). OPEN may also be larger than CLOSED (mirrored servo).
// Angles are on the 500-2500 us scale below (0 = 500 us, 180 = 2500 us).
// Calibrated 2026-12-03 with scripts/halberd_calibrate.py (both servos: bigger angle = more closed).
// LEFT:  open 0, closed 144 (mechanical limit ~148).
// RIGHT: open 0, closed 145 (gear re-seated so 0 = fully open).
// 2026-12-03 14:40: hardware changed, gripper no longer closed fully: team set BOTH closed to 150
// (not re-measured with halberd_calibrate.py; if a servo buzzes/strains when closed, lower it).
// 2026-12-04 08:09: calibrated Day 2 with scooper finger — both fingers fully open at 0 deg,
// fully closed at 151 deg; max opening width verified OK.
// 2026-12-04 12:55: both closed limits set to 152 deg (user request, after the wrist incident).
// =====================================================================================
const float LEFT_OPEN_DEG    = 0.0f;
const float LEFT_CLOSED_DEG  = 152.0f;
const float RIGHT_OPEN_DEG   = 0.0f;
const float RIGHT_CLOSED_DEG = 152.0f;

const uint8_t LEFT_SERVO_PIN  = SERVO_1;
const uint8_t RIGHT_SERVO_PIN = SERVO_2;

// Servo pulse width (us) for angle 0 and angle 180: the FS90MG's full rotation.
// (Dwengo's examples use 900-2100, which is too short for our fingers to close fully.)
const int PULSE_MIN_US = 500;
const int PULSE_MAX_US = 2500;

// Pulse width (us) for angle `deg` on the scale above; use with Servo::writeMicroseconds().
#define FINGER_ANGLE_TO_US(deg) (PULSE_MIN_US + (int)((deg) / 180.0f * (PULSE_MAX_US - PULSE_MIN_US)))
