///|
/// SI units, dimensional analysis, CODATA physical constants, and scientific unit conversions.

///|
/// Exact CODATA 2018/2022 physical constants in SI base units.
pub const SPEED_OF_LIGHT : Double = 299792458.0
pub const PLANCK_H : Double = 6.62607015e-34
pub const HBAR : Double = 1.0545718176461565e-34
pub const ELEMENTARY_CHARGE : Double = 1.602176634e-19
pub const BOLTZMANN_K : Double = 1.380649e-23
pub const AVOGADRO : Double = 6.02214076e23
pub const GAS_CONSTANT_R : Double = 8.31446261815324
pub const FARADAY : Double = 96485.33212331001
pub const ELECTRON_MASS : Double = 9.1093837015e-31
pub const PROTON_MASS : Double = 1.67262192369e-27
pub const ATOMIC_MASS_UNIT : Double = 1.66053906660e-27
pub const VACUUM_PERMITTIVITY : Double = 8.8541878128e-12
pub const BOHR_RADIUS : Double = 5.29177210903e-11
pub const HARTREE_TO_EV : Double = 27.211386245988
pub const EV_TO_J : Double = 1.602176634e-19
pub const ANGSTROM_TO_M : Double = 1.0e-10
pub const NM_TO_M : Double = 1.0e-9
pub const BAR_TO_PA : Double = 1.0e5
pub const ATM_TO_PA : Double = 101325.0

///|
/// SI 7 base dimension exponents: `[L, M, T, I, Theta, N, J]`.
#derive(Eq, Debug)
pub(all) struct Dimension {
  length : Int
  mass : Int
  time : Int
  current : Int
  temperature : Int
  amount : Int
  luminous : Int
}

///|
pub fn Dimension::dimensionless() -> Dimension {
  {
    length: 0,
    mass: 0,
    time: 0,
    current: 0,
    temperature: 0,
    amount: 0,
    luminous: 0,
  }
}

///|
pub fn Dimension::length_dim() -> Dimension {
  { ..Dimension::dimensionless(), length: 1 }
}

///|
pub fn Dimension::mass_dim() -> Dimension {
  { ..Dimension::dimensionless(), mass: 1 }
}

///|
pub fn Dimension::time_dim() -> Dimension {
  { ..Dimension::dimensionless(), time: 1 }
}

///|
pub fn Dimension::current_dim() -> Dimension {
  { ..Dimension::dimensionless(), current: 1 }
}

///|
pub fn Dimension::temperature_dim() -> Dimension {
  { ..Dimension::dimensionless(), temperature: 1 }
}

///|
pub fn Dimension::amount_dim() -> Dimension {
  { ..Dimension::dimensionless(), amount: 1 }
}

///|
pub fn Dimension::energy_dim() -> Dimension {
  { ..Dimension::dimensionless(), length: 2, mass: 1, time: -2 }
}

///|
pub fn Dimension::force_dim() -> Dimension {
  { ..Dimension::dimensionless(), length: 1, mass: 1, time: -2 }
}

///|
pub fn Dimension::pressure_dim() -> Dimension {
  { ..Dimension::dimensionless(), length: -1, mass: 1, time: -2 }
}

///|
pub fn Dimension::frequency_dim() -> Dimension {
  { ..Dimension::dimensionless(), time: -1 }
}

///|
pub fn Dimension::voltage_dim() -> Dimension {
  { ..Dimension::dimensionless(), length: 2, mass: 1, time: -3, current: -1 }
}

///|
pub fn Dimension::resistance_dim() -> Dimension {
  { ..Dimension::dimensionless(), length: 2, mass: 1, time: -3, current: -2 }
}

///|
pub fn Dimension::capacitance_dim() -> Dimension {
  { ..Dimension::dimensionless(), length: -2, mass: -1, time: 4, current: 2 }
}

///|
pub fn Dimension::is_dimensionless(self : Dimension) -> Bool {
  self == Dimension::dimensionless()
}

///|
pub fn Dimension::mul(self : Dimension, other : Dimension) -> Dimension {
  {
    length: self.length + other.length,
    mass: self.mass + other.mass,
    time: self.time + other.time,
    current: self.current + other.current,
    temperature: self.temperature + other.temperature,
    amount: self.amount + other.amount,
    luminous: self.luminous + other.luminous,
  }
}

///|
pub fn Dimension::div(self : Dimension, other : Dimension) -> Dimension {
  {
    length: self.length - other.length,
    mass: self.mass - other.mass,
    time: self.time - other.time,
    current: self.current - other.current,
    temperature: self.temperature - other.temperature,
    amount: self.amount - other.amount,
    luminous: self.luminous - other.luminous,
  }
}

///|
pub fn Dimension::pow(self : Dimension, exp : Int) -> Dimension {
  {
    length: self.length * exp,
    mass: self.mass * exp,
    time: self.time * exp,
    current: self.current * exp,
    temperature: self.temperature * exp,
    amount: self.amount * exp,
    luminous: self.luminous * exp,
  }
}

///|
/// A physical quantity stored canonically in SI base units alongside its `Dimension`.
#derive(Eq, Debug)
pub(all) struct Quantity {
  value : Double
  dim : Dimension
}

///|
pub fn Quantity::new(value : Double, dim : Dimension) -> Quantity {
  { value, dim }
}

///|
pub fn Quantity::scalar(value : Double) -> Quantity {
  { value, dim: Dimension::dimensionless() }
}

///|
/// Named unit constructors storing canonical SI values.
pub fn meters(v : Double) -> Quantity {
  { value: v, dim: Dimension::length_dim() }
}

///|
pub fn nanometers(v : Double) -> Quantity {
  { value: v * NM_TO_M, dim: Dimension::length_dim() }
}

///|
pub fn angstroms(v : Double) -> Quantity {
  { value: v * ANGSTROM_TO_M, dim: Dimension::length_dim() }
}

///|
pub fn kilograms(v : Double) -> Quantity {
  { value: v, dim: Dimension::mass_dim() }
}

///|
pub fn seconds(v : Double) -> Quantity {
  { value: v, dim: Dimension::time_dim() }
}

///|
pub fn hertz(v : Double) -> Quantity {
  { value: v, dim: Dimension::frequency_dim() }
}

///|
pub fn joules(v : Double) -> Quantity {
  { value: v, dim: Dimension::energy_dim() }
}

///|
pub fn electron_volts(v : Double) -> Quantity {
  { value: v * EV_TO_J, dim: Dimension::energy_dim() }
}

///|
pub fn pascals(v : Double) -> Quantity {
  { value: v, dim: Dimension::pressure_dim() }
}

///|
pub fn gigapascals(v : Double) -> Quantity {
  { value: v * 1.0e9, dim: Dimension::pressure_dim() }
}

///|
pub fn kelvin(v : Double) -> Quantity {
  { value: v, dim: Dimension::temperature_dim() }
}

///|
pub fn ohms(v : Double) -> Quantity {
  { value: v, dim: Dimension::resistance_dim() }
}

///|
pub fn farads(v : Double) -> Quantity {
  { value: v, dim: Dimension::capacitance_dim() }
}

///|
/// Dimension-checked addition. Raises `InvalidDimension` if dimensions differ.
pub fn Quantity::add(
  self : Quantity,
  other : Quantity,
) -> Quantity raise @numeric.NumericError {
  if self.dim != other.dim {
    raise @numeric.InvalidDimension("Quantity::add: incompatible physical dimensions")
  }
  { value: self.value + other.value, dim: self.dim }
}

///|
/// Dimension-checked subtraction. Raises `InvalidDimension` if dimensions differ.
pub fn Quantity::sub(
  self : Quantity,
  other : Quantity,
) -> Quantity raise @numeric.NumericError {
  if self.dim != other.dim {
    raise @numeric.InvalidDimension("Quantity::sub: incompatible physical dimensions")
  }
  { value: self.value - other.value, dim: self.dim }
}

///|
pub impl Mul for Quantity with fn mul(self, other) {
  { value: self.value * other.value, dim: self.dim.mul(other.dim) }
}

///|
pub impl Div for Quantity with fn div(self, other) {
  { value: self.value / other.value, dim: self.dim.div(other.dim) }
}

///|
pub impl Neg for Quantity with fn neg(self) {
  { value: -self.value, dim: self.dim }
}

///|
pub fn Quantity::scale(self : Quantity, s : Double) -> Quantity {
  { value: self.value * s, dim: self.dim }
}

///|
/// Converts `self` into the unit represented by `unit_ref` (verifying dimensional equality).
pub fn Quantity::in_unit(
  self : Quantity,
  unit_ref : Quantity,
) -> Double raise @numeric.NumericError {
  if self.dim != unit_ref.dim {
    raise @numeric.InvalidDimension("Quantity::in_unit: incompatible target unit dimension")
  }
  if unit_ref.value == 0.0 {
    raise @numeric.InvalidInput("Quantity::in_unit: zero unit reference")
  }
  self.value / unit_ref.value
}

///|
/// Spectroscopy & physics direct unit conversions.
pub fn ev_to_joule(ev : Double) -> Double {
  ev * EV_TO_J
}

///|
pub fn joule_to_ev(j : Double) -> Double {
  j / EV_TO_J
}

///|
/// Photon energy (eV) to wavelength (nm): `lambda = h*c / E`.
pub fn ev_to_wavelength_nm(ev : Double) -> Double raise @numeric.NumericError {
  if ev <= 0.0 {
    raise @numeric.OutOfRange("ev_to_wavelength_nm: energy must be positive")
  }
  PLANCK_H * SPEED_OF_LIGHT / (ev * EV_TO_J) * 1.0e9
}

///|
/// Photon wavelength (Angstrom) to energy (keV).
pub fn wavelength_angstrom_to_kev(
  lambda_a : Double,
) -> Double raise @numeric.NumericError {
  if lambda_a <= 0.0 {
    raise @numeric.OutOfRange("wavelength_angstrom_to_kev: wavelength must be positive")
  }
  PLANCK_H * SPEED_OF_LIGHT / (lambda_a * ANGSTROM_TO_M * EV_TO_J * 1000.0)
}

///|
/// Photon energy (eV) to wavenumber (cm^-1).
pub fn ev_to_wavenumber_cm1(ev : Double) -> Double {
  ev * EV_TO_J / (PLANCK_H * SPEED_OF_LIGHT * 100.0)
}

///|
pub fn celsius_to_kelvin(c : Double) -> Double {
  c + 273.15
}

///|
pub fn kelvin_to_celsius(k : Double) -> Double {
  k - 273.15
}

///|
pub fn deg_to_rad(deg : Double) -> Double {
  deg * @numeric.PI / 180.0
}

///|
pub fn rad_to_deg(rad : Double) -> Double {
  rad * 180.0 / @numeric.PI
}
