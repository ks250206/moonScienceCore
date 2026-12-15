///|
/// Discrete-time PID controller with:
/// - Derivative-on-measurement (eliminates derivative kick on setpoint steps)
/// - First-order low-pass derivative filter (`tau_d`)
/// - Conditional-integration anti-windup clamping when actuator output saturates
/// - Bumpless `reset(measurement?, output?)` transfer

///|
/// Discrete-time PID feedback controller.
pub struct PidController {
  kp : Double
  ki : Double
  kd : Double
  out_min : Double?
  out_max : Double?
  tau_d : Double
  anti_windup : Bool
  mut integral : Double
  mut prev_measurement : Double?
  mut d_filtered : Double
}

///|
/// Clamps `u` to `[out_min, out_max]` when output bounds are configured.
fn PidController::clamp_output(self : PidController, u : Double) -> Double {
  let mut v = u
  match self.out_min {
    Some(lo) => if v < lo { v = lo }
    None => ()
  }
  match self.out_max {
    Some(hi) => if v > hi { v = hi }
    None => ()
  }
  v
}

///|
/// Constructs a discrete-time `PidController`.
/// - `kp`, `ki`, `kd`: proportional, integral, and derivative gains.
/// - `out_min`, `out_max`: optional actuator saturation limits (`out_min <= out_max`).
/// - `tau_d`: derivative low-pass filter time constant in seconds (`>= 0`, `0` = unfiltered).
/// - `anti_windup`: enable conditional-integration clamping when saturated (default `true`).
pub fn PidController::new(
  kp : Double,
  ki : Double,
  kd : Double,
  out_min? : Double,
  out_max? : Double,
  tau_d? : Double = 0.0,
  anti_windup? : Bool = true,
) -> PidController raise @numeric.NumericError {
  if !@numeric.is_finite(kp) ||
    !@numeric.is_finite(ki) ||
    !@numeric.is_finite(kd) {
    raise @numeric.InvalidInput("PidController::new: gains must be finite")
  }
  if tau_d < 0.0 || !@numeric.is_finite(tau_d) {
    raise @numeric.InvalidInput(
      "PidController::new: tau_d must be finite and >= 0",
    )
  }
  match (out_min, out_max) {
    (Some(lo), Some(hi)) =>
      if lo > hi || !@numeric.is_finite(lo) || !@numeric.is_finite(hi) {
        raise @numeric.InvalidInput(
          "PidController::new: requires finite out_min <= out_max",
        )
      }
    (Some(lo), None) =>
      if !@numeric.is_finite(lo) {
        raise @numeric.InvalidInput(
          "PidController::new: out_min must be finite",
        )
      }
    (None, Some(hi)) =>
      if !@numeric.is_finite(hi) {
        raise @numeric.InvalidInput(
          "PidController::new: out_max must be finite",
        )
      }
    (None, None) => ()
  }
  {
    kp,
    ki,
    kd,
    out_min,
    out_max,
    tau_d,
    anti_windup,
    integral: 0.0,
    prev_measurement: None,
    d_filtered: 0.0,
  }
}

///|
/// Resets controller state with optional truly bumpless transfer initialization:
/// - `measurement`: sets initial previous measurement to avoid an initial derivative spike.
/// - `output`: desired initial controller output for bumpless handoff.
/// - `setpoint`: optional current setpoint; when both `output` and `measurement` are supplied,
///   preloads `integral = clamp(output) - kp * (setpoint - measurement)` so the very first
///   `step(setpoint, measurement, dt)` starts smoothly at `output` even when `err != 0`.
pub fn PidController::reset(
  self : PidController,
  measurement? : Double,
  output? : Double,
  setpoint? : Double,
) -> Unit {
  self.prev_measurement = measurement
  self.d_filtered = 0.0
  self.integral = match output {
    Some(u) => {
      let clamped_u = self.clamp_output(u)
      match (setpoint, measurement) {
        (Some(sp), Some(meas)) => clamped_u - self.kp * (sp - meas)
        _ => clamped_u
      }
    }
    None => 0.0
  }
}

///|
/// Returns the current accumulated integral contribution.
pub fn PidController::integral(self : PidController) -> Double {
  self.integral
}

///|
/// Advances the PID controller by one sample interval `dt` and returns the control output.
/// Uses derivative-on-measurement (`-kd * dy/dt` filtered through `tau_d`) so setpoint
/// step changes never cause a derivative kick.
pub fn PidController::step(
  self : PidController,
  setpoint : Double,
  measurement : Double,
  dt : Double,
) -> Double {
  let err = setpoint - measurement
  let p_term = self.kp * err
  if dt <= 0.0 || !@numeric.is_finite(dt) {
    return self.clamp_output(p_term + self.integral + self.d_filtered)
  }
  // Derivative-on-measurement with unconditionally stable 1st-order LPF
  match self.prev_measurement {
    Some(prev_m) => {
      let dm = (measurement - prev_m) / dt
      if self.tau_d <= 0.0 {
        self.d_filtered = -self.kd * dm
      } else {
        let alpha = self.tau_d / (self.tau_d + dt)
        self.d_filtered = alpha * self.d_filtered +
          (1.0 - alpha) * (-self.kd * dm)
      }
    }
    None => self.d_filtered = 0.0
  }
  self.prev_measurement = Some(measurement)
  let di = self.ki * err * dt
  let i_cand = self.integral + di
  let u_raw = p_term + i_cand + self.d_filtered
  let u_sat = self.clamp_output(u_raw)
  if self.anti_windup {
    let saturated_high = u_raw > u_sat
    let saturated_low = u_raw < u_sat
    if (saturated_high && di > 0.0) || (saturated_low && di < 0.0) {
      // Freeze integral to prevent windup while saturated in the same direction
      ()
    } else {
      self.integral = self.clamp_output(i_cand)
    }
    self.clamp_output(p_term + self.integral + self.d_filtered)
  } else {
    self.integral = i_cand
    u_sat
  }
}
