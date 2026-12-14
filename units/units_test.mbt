///|
test "dimensional analysis and unit conversions" {
  // Ohm * Farad = Time (RC time constant)
  let r = @units.ohms(1000.0)
  let c = @units.farads(1.0e-6)
  let tau = r * c
  assert_eq(tau.dim, @units.Dimension::time_dim())
  assert_true(@numeric.approx_eq(tau.in_unit(@units.seconds(1.0)), 1.0e-3))

  // Force * Length = Energy
  let d = @units.angstroms(10.0)
  assert_true(@numeric.approx_eq(d.in_unit(@units.nanometers(1.0)), 1.0))

  // Cu K-alpha wavelength 1.5406 A ~= 8.0478 keV
  let kev = @units.wavelength_angstrom_to_kev(1.5406)
  assert_true(@numeric.approx_eq(kev, 8.0478, rtol=1.0e-3))

  // Adding length and time raises InvalidDimension
  let bad = try {
    ignore(@units.meters(1.0).add(@units.seconds(1.0)))
    false
  } catch {
    @numeric.InvalidDimension(_) => true
    _ => false
  }
  assert_true(bad)
}
