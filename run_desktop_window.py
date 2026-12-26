"""Optional native Windows desktop MuJoCo viewer launcher for Unitree Go2."""

import os
import time

import mujoco
import mujoco.viewer
import numpy as np


def main() -> None:
  scene_path = os.path.join(
      os.path.dirname(os.path.abspath(__file__)), 'unitree_go2', 'scene.xml'
  )
  model = mujoco.MjModel.from_xml_path(scene_path)
  data = mujoco.MjData(model)

  key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, 'home')
  if key_id >= 0:
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

  nu = int(model.nu)
  qpos_adr = np.array(
      [int(model.jnt_qposadr[int(model.actuator_trnid[i, 0])]) for i in range(nu)],
      dtype=np.int32,
  )
  dof_adr = np.array(
      [int(model.jnt_dofadr[int(model.actuator_trnid[i, 0])]) for i in range(nu)],
      dtype=np.int32,
  )
  home_q = (
      model.key_qpos[key_id, qpos_adr].copy()
      if key_id >= 0
      else np.zeros(nu, dtype=np.float64)
  )
  ctrl_min = model.actuator_ctrlrange[:, 0]
  ctrl_max = model.actuator_ctrlrange[:, 1]
  kp, kd = 35.0, 1.5

  with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
      step_start = time.time()
      tau = kp * (home_q - data.qpos[qpos_adr]) - kd * data.qvel[dof_adr]
      data.ctrl[:] = np.clip(tau, ctrl_min, ctrl_max)
      mujoco.mj_step(model, data)
      viewer.sync()
      elapsed = time.time() - step_start
      if elapsed < model.opt.timestep:
        time.sleep(model.opt.timestep - elapsed)


if __name__ == '__main__':
  main()
