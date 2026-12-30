# Fixed-camera calibration

Use a rigid body bracket. Choose any position and orientation that passes visibility and working-distance trials. A moving joint needs a timestamped dynamic transform adapter, which is unsupported. Refit after moving a bracket or changing a profile. No floor or arm tags required.

## Conventions

Use metres, seconds and radians. Camera optical coordinates are right, down, forward with depth as optical Z. Base X points forward, Y left, Z up. Define a right-handed arm frame at the measured pivot, record its axes and measure the tool centre point (TCP) between the grasp faces. T_destination_source maps homogeneous column vectors. Compute p_arm = T_arm_base T_base_cam p_cam. Vendor input units and mapping remain separate. Nominal poses never supply ground truth.

Start with measured translation of the optical centre and orientation of its axes relative to the base. vision.geometry.measured(xyz,rpy) uses Rz(yaw) Ry(pitch) Rx(roll), including the optical-to-body axis change. A tape measurement supplies an initial estimate only. Check orthogonality, determinant +1, axis signs and plausible physical dimensions.

## Capture and fit

1. Record device serial, firmware, resolution, format, frame rate, mount ID, date, intrinsics and distortion model. Use factory calibration verified with measured points or fit with multiple tilted checkerboard views. Reject an unsupported distortion model. Align depth to color and convert once using measured SDK depth units. See [RealSense projection and frame alignment](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0).
2. Sweep a reference block from far to near in the actual profile, checking surface reflectance, edges, shadows and centre. Measure error, valid fraction and holes versus surveyed range. Derive min_z and max_z with margins. Historical D435i observations are roughly 28–30 cm minimum at 848×480 or 1280×720, 16–20 cm at lower profiles. Start with the team's 35–45 cm or higher mounting guidance and verify every pickup and carry position. Test the actual camera. Log occlusion by the arm and any blind approach interval.
3. Mark external points across the pickup workspace at several heights. Measure their base coordinates independently with a jig or a surveyed tool touch. For touch measurements capture before occlusion and measure the TCP physically. Reserve separate points at edges and near contact. Record each paired optical XYZ and base XYZ in the same order. An external fiducial board is optional.
4. Store the camera section privately with the same keys as configs/simulation.yaml, replacing all synthetic values. Use the matching lens and preliminary proper transforms. Capture with the procedure in [model guide](MODEL_TRAINING_GUIDE.md). Read u,v from the preview. For the first frame of a session run

```powershell
python -m vision.calibrate point local/profile.yaml local/board01 211 147
python -m vision.calibrate fit local/pairs.json local/fit-v1.json
```

The sample pixel is illustrative. A null point needs recapture. The private JSON input has lens (the lens keys of the camera section), camera_serial and mount strings, workspace as [[x, y, z] low, [x, y, z] high] in base coordinates, T_arm_base as a 4×4 matrix, train as [camera_points, base_points] with at least four pairs, and held in the same layout with at least three independent pairs. Each point has three numbers. Use many more than the minimum. Points close together fit well and are still wrong elsewhere, so both sets must spread at least 3 cm and reach the workspace: its farthest corner may lie at most three spreads from their centre. Fitting uses SVD without scale or reflection and reports training RMS and maximum held-out distance in metres. Inspect individual residuals with vision.geometry.errors. Versioned output refuses overwrite.

5. Specify maximum acceptable error **before** fitting based on remaining jaw clearance after depth noise, alignment, compliance and stopping error. Survey a fresh startup check set. Use CalibrationRecord.load(path).valid(lens, camera_serial, mount, time.time(), max_age_seconds, tolerance_m, (optical, base)) with the measured limits. Lens values may differ by rounding only. Repeat fits from version 1 records. Reject exceptions, absent records, changed mount/profile/camera, excessive age, fit error or check error. Only then use the record's base_cam and arm_base as T_base_cam and T_arm_base in Geometry. Version the lens and depth profile together. This procedure does not unlock hardware.
6. Verify known positions throughout the approach, independently of training points. RGB-D detection uses an inner region, finite depth bounds, minimum support and median consensus. surface_z excludes the floor and implausible heights. Geometry.plane intersects a ray with a surveyed horizontal plane for constrained checks only. It cannot measure a toy's height.

## Preview a recorded session

For a private RGB-D session with a trusted local model, add model, classes (in trained index order), policy, zones, tape and optional unsorted to local/profile.yaml. Also add navigation with yaw_rad_per_ms and m_per_ms, footprints and model.resize. Use a survey JSON with camera_serial, mount, max_age_seconds, tolerance_m and check in the same paired layout as held. Use independent reference measurements from the matching setup. The following command checks the fit before loading the model.

```powershell
python -m vision.replay local/profile.yaml local/fit-v1.json local/survey.json local/scene01
```

Read one JSON record per frame with measured outlines, track, class, box, confidence, visibility, policy color and estimated base and arm coordinates. A null position means insufficient depth evidence. The policy color alone does not authorize a grasp. This path has no robot transport. The included regression substitutes synthetic detections for the absent private model.

## Recovery

Use vision.geometry.tool_reference with a clicked pixel or a single isolated HSV feature co-located with a measured TCP, across multiple poses. Calibrate offsets separately if the visible feature is elsewhere. VisualEvidence compares the associated target and gripper in 3D. Require visibility, sufficient height and independent empty-gripper evidence. Occlusion means unknown. Verify actual placement inside the boundary after withdrawal.

After an impact, sag or observation failure stop and assess payload and power. Recheck fixed base references, alignment and lens profile before resuming. If those still pass while the TCP deviates, inspect offsets, horn slip, backlash and load. Refit only on evidence of a changed transform or profile. Escalate invisible, recurring or unsafe faults to the operator.
