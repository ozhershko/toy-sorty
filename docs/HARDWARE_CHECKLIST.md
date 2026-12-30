# Kit evidence and supervised gates

Read-only root is the sibling directory `QD007 V1.4`. The exact English Arduino directory under that root is

```text
ACEBOTT QD007 ESP32 Robot Arm Car V2 Tutorial V1.4/English/Arduino(Experienced  Learner)/
```

There are two spaces before Learner. The local inventory has eight PDFs, six SB3 projects, six Arduino sketches and two library ZIPs. No separate QD001 tutorial or implementations of ACB_SmartCar_V2 or ultrasonic appeared, including in archive member lists. No redistribution license established for the kit. Keep these originals private.

| Relative evidence | Findings |
|---|---|
| 0.Must read before use.pdf pp. 1–3 | Prerequisite QD001 setup and separate preassembly servo alignment |
| 1.Tutorial/Robot Arm Car Tutorial.pdf pp. 10–17, 20–24 | Chassis disc reference, offset adjustments, position and stacking examples. Assembly affects pickup |
| 3.Assemble Robot Arm Car/Assembly steps.pdf p. 31, Step 30 | GPIO25 chassis, 26 shoulder, 27 elbow, 33 wrist, 4 claw. Servo signal yellow, V red, ground brown. Confirm actual harness |
| 5.Robot Arm Coordinate Diagram.pdf | A4 template X right from -13 to 13, Y forward 0 to 19, align shaded base. Verify printed scale |
| 4.Arduino program/servo_90/servo_90.ino | Drives five servos. Never use as unattended startup |
| 4.Arduino program/lesson1/Joint_Control/Joint_Control.ino | Serial example orders chassis, elbow, shoulder, wrist, claws in degrees. Adds 500 ms after each call |
| 4.Arduino program/lesson1/Inverse_Kinematics/Inverse_Kinematics.ino | Wrist 0..180 and claw 90..180 checked. Sends these first with 1 s delays, then PtpCmd |
| 4.Arduino program/lesson2/Robot_Arm_Car_Stacking/Robot_Arm_Car_Stacking.ino | ACB_SmartCar_V2 Init(), Move(Stop,0), Forward, Contrarotate, Clockwise. ultrasonic Init(13,14), Ranging(). Line inputs L/M/R 35/36/39 |
| 4.Arduino program/lesson3/Web_Controlled_Robot_Arm_Car/Web_Controlled_Robot_Arm_Car.ino | Web server and slider state. Excluded from TS2 |
| 4.Arduino program/lesson4/App_Control/App_Control.ino | Additional Backward command, WiFi/app and camera includes. No app or network control used |
| 2.Add library files/ACB_CAR_ARM.zip → ACB_CAR_ARM/ACB_CAR_ARM.h and ACB_CAR_ARM.cpp | Requires Arduino.h, ESP32Servo.h, esp_http_server.h. Stateful blocking commands |
| 2.Add library files/ESP32Servo.zip → ESP32Servo/library.properties, src/ESP32Servo.cpp, src/ESP32PWM.cpp | Version 1.2.1. Servo reads reflect output pulse state. Requires legacy ledcSetup and ledcAttachPin, removed in [Arduino ESP32 3.0](https://docs.espressif.com/projects/arduino-esp32/en/latest/migration_guides/2.x_to_3.0.html). Check board-compatible 2.x core or reviewed port |

### Library boundaries

ARM_init(25,26,27,33,4) swaps its last two arguments internally to the correct claw/wrist servo instances. It attaches and commands a preset pose with 1000 + 1500 ms delays. ChassisCmd, ShoulderCmd, ElbowCmd, WristCmd and ClawsCmd each take an int and return void. They map nominal 0..180 to 400..2400 microseconds before the servo library applies its own limits. This is **not a safe joint range**. Default interpolation has 20 iterations with 20 ms delays. Speed uses integer 1000/speeds after partial validation. Zero risks division by zero. Joint calls do not guarantee the endpoint or validate all angle limits. Offsets differ between examples.

PtpCmd(float x,float y,float z) returns void. Initial numeric bounds are X ±25, Y 0..25, Z 0..36, radius 12..25 around (0,0,11), excluding X=Y=0 below Z=28. These are vendor input checks only. It has axis-specific corrections, scales coordinates by 100, uses L0/L1/L2 of 800/700/1200, and selects a single inverse cosine solution. Some domain checks lack effective aborts. It commands chassis, elbow and shoulder sequentially, with three 20 × 20 ms loops and 200 + 100 ms pauses. Early rejection may print and return. The header labels separate lengths in inches, inconsistent with the apparent centimetre grid. No trustworthy metric conversion or physical reach follows. Measure origin, signs, scale, joint coupling, offsets and endpoints before defining T_arm_base or a vendor adapter.

### Commissioning record

Use [remaining tasks](REMAINING_TASKS.md) as the sign-off sheet. Keep signed measurements under local/. No sign-off exists in this checkout.

- [ ] Team and lab supervisor identify actual board, motor driver, battery, regulator, servo variants and harness. Verify pin polarity, permitted logic levels, shared reference and supply protection against their datasheets with power isolated. Do not infer current or torque ratings from the drawing.
- [ ] Establish controlled exclusion area, support the arm and payload, identify pinch/drop hazards and verify independent emergency isolation and restart prevention. Electronic STOP cannot hold a falling load. Review [robot safety considerations](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4) with the lab.
- [ ] Firmware lead traces motor initialization and sensor timing from the missing QD001 sources. Prove stationary boot/reset and stop with instrumentation on a restrained rig. Record cutoff and worst communication loss latency.
- [ ] Mechanical lead measures actual unloaded positions and supplies. Stop on sag, stalls, overheating, voltage dips, slipping or unexpected motion. Diagnose mechanics and power before retrying with any payload.
- [ ] Validate light inert loads incrementally on a supported rig. Document safe sustained limits, duty cycle, temperature rise, worst hold and location error. A stall torque figure cannot substitute for continuous performance.
- [ ] Demonstrate independent observation and verified safe recovery, then repeat calibration checks, approach and empty-zone placement under supervision. No child, bystander or unattended operation.
