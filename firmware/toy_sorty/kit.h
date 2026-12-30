#pragma once
// Optional interface checks against privately supplied Arduino libraries.
// No servo attach, initialization motion or automatic arm calls from the sketch.
#ifdef TOY_SORTY_KIT
#include <ACB_SmartCar_V2.h>
#include <ultrasonic.h>
#include <ACB_CAR_ARM.h>
struct Kit {
  ACB_SmartCar_V2 drive;
  ultrasonic sonar;
  ACB_CAR_ARM arm;
  void initStopped() {
    drive.Init();
    drive.Move(Stop,0);
    sonar.Init(13,14);
  }
  void stop() { drive.Move(Stop,0); }
  // Compile-check vendor signatures only. Never invoke from serial or the watchdog loop.
  void checkBindings(float x,float y,float z,int deg) {
    arm.PtpCmd(x,y,z);
    arm.ChassisCmd(deg);
    arm.ShoulderCmd(deg);
    arm.ElbowCmd(deg);
    arm.WristCmd(deg);
    arm.ClawsCmd(deg);
    (void)sonar.Ranging();
  }
};
#endif
