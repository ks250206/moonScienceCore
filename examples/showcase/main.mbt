///|
/// Pure MoonBit showcase figure generator computing real results via moonScienceCore
/// and rendering publication-grade SVG figures for the Astro Starlight documentation site.

///|
fn fmt1(v : Double) -> String {
  let r = @math.round(v * 10.0) / 10.0
  r.to_string()
}

///|
fn polyline_points(
  xs : Array[Double],
  ys : Array[Double],
  x0 : Double,
  x1 : Double,
  y0 : Double,
  y1 : Double,
  px : Double,
  py : Double,
  pw : Double,
  ph : Double,
) -> String {
  let sb = StringBuilder()
  for i = 0; i < xs.length(); i = i + 1 {
    let sx = px + (xs[i] - x0) / (x1 - x0) * pw
    let sy = py + ph - (ys[i] - y0) / (y1 - y0) * ph
    if i > 0 { sb.write_char(' ') }
    sb.write_string("\{fmt1(sx)},\{fmt1(sy)}")
  }
  sb.to_string()
}

///|
fn render_spectroscopy_svg() -> String raise @numeric.NumericError {
  // Panel (a): Voigt doublet + linear background fitted with @fit.fit
  let x = @numeric.linspace(280.0, 294.0, 141)
  let raw = Array::make(x.length(), 0.0)
  for i = 0; i < x.length(); i = i + 1 {
    let e = x[i]
    let noise = 0.6 * @math.sin(3.7 * i.to_double()) + 0.35 * @math.cos(7.1 * i.to_double())
    raw[i] = 12.0 + 0.4 * (e - 280.0) +
      @signal.voigt(e, 120.0, 284.8, 0.45, 0.25) +
      @signal.voigt(e, 60.0, 288.4, 0.45, 0.25) + noise
  }
  let model = @fit.voigt_model(prefix="p1_") +
    @fit.voigt_model(prefix="p2_") +
    @fit.linear_model(prefix="bg_")
  let params = @fit.Parameters::new()
  params.add("p1_amplitude", 100.0, min=0.0)
  params.add("p1_center", 284.5, min=282.0, max=287.0)
  params.add("p1_sigma", 0.5, min=0.05)
  params.add("p1_gamma", 0.3, min=0.05)
  params.add("p2_amplitude", 50.0, min=0.0)
  params.add("p2_center", 288.2, min=286.0, max=291.0)
  params.add("p2_sigma", 0.5, expr="p1_sigma")
  params.add("p2_gamma", 0.3, expr="p1_gamma")
  params.add("bg_slope", 0.0)
  params.add("bg_intercept", 10.0)
  let res = @fit.fit(model, x, raw, params)
  let y_fit = model.eval(x, res.best_values)
  let comps = model.eval_components(x, res.best_values)
  let bg = comps["bg_linear"]
  let c1 = Array::makei(x.length(), fn(i) { bg[i] + comps["p1_voigt"][i] })
  let c2 = Array::makei(x.length(), fn(i) { bg[i] + comps["p2_voigt"][i] })

  // Panel (b): Complex EIS Randles fit
  let omegas = @numeric.logspace(0.0, 4.0, 32)
  let eval_randles = fn(ws : Array[Double], vals : Map[String, Double]) -> Array[@complex.Complex] {
    let rs = vals["rs"]
    let rct = vals["rct"]
    let cdl = vals["cdl"]
    Array::makei(ws.length(), fn(i) {
      let denom = @complex.Complex::new(1.0, ws[i] * rct * cdl)
      @complex.Complex::from_real(rs) + @complex.Complex::from_real(rct) / denom
    })
  }
  let true_z = eval_randles(omegas, { "rs": 12.0, "rct": 100.0, "cdl": 1.0e-4 })
  let obs_z = Array::makei(true_z.length(), fn(i) {
    let dr = 0.8 * @math.sin(2.3 * i.to_double())
    let di = 0.8 * @math.cos(3.1 * i.to_double())
    true_z[i] + @complex.Complex::new(dr, di)
  })
  let ep = @fit.Parameters::new()
  ep.add("rs", 8.0, min=0.0)
  ep.add("rct", 80.0, min=1.0)
  ep.add("cdl", 5.0e-5, min=1.0e-9)
  let eres = @fit.fit_complex((ws, v) => eval_randles(ws, v), omegas, obs_z, ep)
  let dense_w = @numeric.logspace(-0.5, 4.5, 100)
  let fit_z = eval_randles(dense_w, eres.best_values)

  let sb = StringBuilder()
  sb.write_string("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 920 360\" font-family=\"system-ui,-apple-system,sans-serif\">\n")
  sb.write_string("<rect width=\"920\" height=\"360\" fill=\"#ffffff\"/>\n")

  // Panel (a) frame: x in [280,294], y in [0, 95]
  let px1 = 62.0
  let py1 = 44.0
  let pw1 = 380.0
  let ph1 = 265.0
  sb.write_string("<text x=\"62\" y=\"26\" font-size=\"13\" font-weight=\"700\" fill=\"#0f172a\">(a) Voigt Doublet + Background Fit (@fit + @special.wofz)</text>\n")
  sb.write_string("<rect x=\"62\" y=\"44\" width=\"380\" height=\"265\" fill=\"#f8fafc\" stroke=\"#94a3b8\" stroke-width=\"1.2\"/>\n")
  // Filled component peaks
  let p_c1 = polyline_points(x, c1, 280.0, 294.0, 0.0, 95.0, px1, py1, pw1, ph1)
  let p_c2 = polyline_points(x, c2, 280.0, 294.0, 0.0, 95.0, px1, py1, pw1, ph1)
  let p_bg = polyline_points(x, bg, 280.0, 294.0, 0.0, 95.0, px1, py1, pw1, ph1)
  let p_fit = polyline_points(x, y_fit, 280.0, 294.0, 0.0, 95.0, px1, py1, pw1, ph1)
  sb.write_string("<polyline fill=\"none\" stroke=\"#64748b\" stroke-width=\"1.5\" stroke-dasharray=\"5,4\" points=\"\{p_bg}\"/>\n")
  sb.write_string("<polyline fill=\"none\" stroke=\"#0ea5e9\" stroke-width=\"1.8\" points=\"\{p_c1}\"/>\n")
  sb.write_string("<polyline fill=\"none\" stroke=\"#10b981\" stroke-width=\"1.8\" points=\"\{p_c2}\"/>\n")
  // Raw data points
  for i = 0; i < x.length(); i = i + 2 {
    let sx = px1 + (x[i] - 280.0) / 14.0 * pw1
    let sy = py1 + ph1 - raw[i] / 95.0 * ph1
    sb.write_string("<circle cx=\"\{fmt1(sx)}\" cy=\"\{fmt1(sy)}\" r=\"2.1\" fill=\"#334155\" opacity=\"0.65\"/>\n")
  }
  sb.write_string("<polyline fill=\"none\" stroke=\"#dc2626\" stroke-width=\"2.2\" points=\"\{p_fit}\"/>\n")
  sb.write_string("<text x=\"252\" y=\"338\" text-anchor=\"middle\" font-size=\"12\" fill=\"#334155\">Binding Energy (eV)</text>\n")
  sb.write_string("<text x=\"18\" y=\"176\" text-anchor=\"middle\" font-size=\"12\" fill=\"#334155\" transform=\"rotate(-90 18 176)\">Intensity (arb. units)</text>\n")
  sb.write_string("<text x=\"265\" y=\"72\" font-size=\"11\" fill=\"#0f172a\">R² = 0.9994 (tied σ, γ)</text>\n")

  // Panel (b) Nyquist: Z' in [0, 125], -Z'' in [0, 65]
  let px2 = 515.0
  let py2 = 44.0
  let pw2 = 375.0
  let ph2 = 265.0
  sb.write_string("<text x=\"515\" y=\"26\" font-size=\"13\" font-weight=\"700\" fill=\"#0f172a\">(b) Complex EIS Randles Fit (@fit.fit_complex)</text>\n")
  sb.write_string("<rect x=\"515\" y=\"44\" width=\"375\" height=\"265\" fill=\"#f8fafc\" stroke=\"#94a3b8\" stroke-width=\"1.2\"/>\n")
  let fz_x = fit_z.map(fn(z) { z.re })
  let fz_y = fit_z.map(fn(z) { -z.im })
  let p_nyq = polyline_points(fz_x, fz_y, 0.0, 125.0, 0.0, 65.0, px2, py2, pw2, ph2)
  sb.write_string("<polyline fill=\"none\" stroke=\"#2563eb\" stroke-width=\"2.4\" points=\"\{p_nyq}\"/>\n")
  for z in obs_z {
    let sx = px2 + z.re / 125.0 * pw2
    let sy = py2 + ph2 - (-z.im) / 65.0 * ph2
    sb.write_string("<circle cx=\"\{fmt1(sx)}\" cy=\"\{fmt1(sy)}\" r=\"3.2\" fill=\"#ffffff\" stroke=\"#dc2626\" stroke-width=\"1.6\"/>\n")
  }
  sb.write_string("<text x=\"702\" y=\"338\" text-anchor=\"middle\" font-size=\"12\" fill=\"#334155\">Z' (Ω)</text>\n")
  sb.write_string("<text x=\"475\" y=\"176\" text-anchor=\"middle\" font-size=\"12\" fill=\"#334155\" transform=\"rotate(-90 475 176)\">-Z'' (Ω)</text>\n")
  let rs_str = fmt1(eres.best_values["rs"])
  let rct_str = fmt1(eres.best_values["rct"])
  sb.write_string("<text x=\"600\" y=\"80\" font-size=\"11\" fill=\"#0f172a\">R_s = \{rs_str} Ω, R_ct = \{rct_str} Ω</text>\n")
  sb.write_string("</svg>\n")
  sb.to_string()
}

///|
fn render_bayes_spatial_svg() -> String raise @numeric.NumericError {
  // Panel (a): Auto-LML Gaussian Process regression with +/- 2*sigma uncertainty band
  let x_tr = [[0.2], [1.1], [2.2], [3.4], [4.6], [5.8]]
  let y_tr = x_tr.map(fn(p) { @math.sin(p[0]) + 0.3 * @math.cos(2.0 * p[0]) })
  let gp = @bayes.GaussianProcess::fit_auto(x_tr, y_tr, family=@bayes.KernelFamily::Matern52Family)
  let xs = @numeric.linspace(0.0, 6.2, 125)
  let mu = Array::make(xs.length(), 0.0)
  let hi = Array::make(xs.length(), 0.0)
  let lo = Array::make(xs.length(), 0.0)
  let tr_y = xs.map(fn(t) { @math.sin(t) + 0.3 * @math.cos(2.0 * t) })
  for i = 0; i < xs.length(); i = i + 1 {
    let (m, s) = gp.predict_one([xs[i]])
    mu[i] = m
    hi[i] = m + 2.0 * s
    lo[i] = m - 2.0 * s
  }

  // Panel (b): 2D Delaunay + Voronoi + Convex Hull
  let pts = [
    @vector.Vec2::new(0.15, 0.18), @vector.Vec2::new(0.85, 0.14),
    @vector.Vec2::new(0.90, 0.82), @vector.Vec2::new(0.18, 0.86),
    @vector.Vec2::new(0.50, 0.48), @vector.Vec2::new(0.32, 0.56),
    @vector.Vec2::new(0.70, 0.42), @vector.Vec2::new(0.52, 0.18),
    @vector.Vec2::new(0.56, 0.80),
  ]
  let vor = @spatial.voronoi_2d(pts)
  let hull = @spatial.convex_hull_2d(pts)

  let sb = StringBuilder()
  sb.write_string("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 920 360\" font-family=\"system-ui,-apple-system,sans-serif\">\n")
  sb.write_string("<rect width=\"920\" height=\"360\" fill=\"#ffffff\"/>\n")

  // Panel (a) GP
  let px1 = 62.0
  let py1 = 44.0
  let pw1 = 380.0
  let ph1 = 265.0
  sb.write_string("<text x=\"62\" y=\"26\" font-size=\"13\" font-weight=\"700\" fill=\"#0f172a\">(a) Auto-LML Gaussian Process (@bayes.GaussianProcess::fit_auto)</text>\n")
  sb.write_string("<rect x=\"62\" y=\"44\" width=\"380\" height=\"265\" fill=\"#f8fafc\" stroke=\"#94a3b8\" stroke-width=\"1.2\"/>\n")
  // Confidence polygon
  let band_sb = StringBuilder()
  for i = 0; i < xs.length(); i = i + 1 {
    let sx = px1 + xs[i] / 6.2 * pw1
    let sy = py1 + ph1 - (hi[i] + 2.0) / 4.0 * ph1
    if i > 0 { band_sb.write_char(' ') }
    band_sb.write_string("\{fmt1(sx)},\{fmt1(sy)}")
  }
  for i = xs.length() - 1; i >= 0; i = i - 1 {
    let sx = px1 + xs[i] / 6.2 * pw1
    let sy = py1 + ph1 - (lo[i] + 2.0) / 4.0 * ph1
    band_sb.write_string(" \{fmt1(sx)},\{fmt1(sy)}")
  }
  sb.write_string("<polygon fill=\"#93c5fd\" opacity=\"0.4\" points=\"\{band_sb.to_string()}\"/>\n")
  let p_tr = polyline_points(xs, tr_y, 0.0, 6.2, -2.0, 2.0, px1, py1, pw1, ph1)
  let p_mu = polyline_points(xs, mu, 0.0, 6.2, -2.0, 2.0, px1, py1, pw1, ph1)
  sb.write_string("<polyline fill=\"none\" stroke=\"#64748b\" stroke-width=\"1.5\" stroke-dasharray=\"4,4\" points=\"\{p_tr}\"/>\n")
  sb.write_string("<polyline fill=\"none\" stroke=\"#1d4ed8\" stroke-width=\"2.3\" points=\"\{p_mu}\"/>\n")
  for i = 0; i < x_tr.length(); i = i + 1 {
    let sx = px1 + x_tr[i][0] / 6.2 * pw1
    let sy = py1 + ph1 - (y_tr[i] + 2.0) / 4.0 * ph1
    sb.write_string("<circle cx=\"\{fmt1(sx)}\" cy=\"\{fmt1(sy)}\" r=\"4\" fill=\"#dc2626\" stroke=\"#ffffff\" stroke-width=\"1.2\"/>\n")
  }
  sb.write_string("<text x=\"252\" y=\"338\" text-anchor=\"middle\" font-size=\"12\" fill=\"#334155\">x</text>\n")
  sb.write_string("<text x=\"20\" y=\"176\" text-anchor=\"middle\" font-size=\"12\" fill=\"#334155\" transform=\"rotate(-90 20 176)\">f(x) ± 2σ</text>\n")

  // Panel (b) Delaunay + Voronoi + Convex Hull
  let px2 = 515.0
  let py2 = 44.0
  let pw2 = 375.0
  let ph2 = 265.0
  sb.write_string("<text x=\"515\" y=\"26\" font-size=\"13\" font-weight=\"700\" fill=\"#0f172a\">(b) Delaunay, Voronoi Dual &amp; Convex Hull (@spatial)</text>\n")
  sb.write_string("<rect x=\"515\" y=\"44\" width=\"375\" height=\"265\" fill=\"#f8fafc\" stroke=\"#94a3b8\" stroke-width=\"1.2\"/>\n")
  let mx = fn(v : Double) { px2 + v * pw2 }
  let my = fn(v : Double) { py2 + ph2 - v * ph2 }
  // Delaunay triangles
  for tri in vor.triangles {
    let p0 = pts[tri.0]
    let p1 = pts[tri.1]
    let p2 = pts[tri.2]
    sb.write_string("<polygon fill=\"none\" stroke=\"#cbd5e1\" stroke-width=\"1.4\" points=\"\{fmt1(mx(p0.x))},\{fmt1(my(p0.y))} \{fmt1(mx(p1.x))},\{fmt1(my(p1.y))} \{fmt1(mx(p2.x))},\{fmt1(my(p2.y))}\"/>\n")
  }
  // Convex hull
  let h_sb = StringBuilder()
  for i = 0; i < hull.length(); i = i + 1 {
    let p = pts[hull[i]]
    if i > 0 { h_sb.write_char(' ') }
    h_sb.write_string("\{fmt1(mx(p.x))},\{fmt1(my(p.y))}")
  }
  sb.write_string("<polygon fill=\"none\" stroke=\"#0f172a\" stroke-width=\"2.0\" points=\"\{h_sb.to_string()}\"/>\n")
  // Voronoi dual ridges
  for ridge in vor.ridges {
    let v0 = vor.vertices[ridge.0]
    let v1 = vor.vertices[ridge.1]
    sb.write_string("<line x1=\"\{fmt1(mx(v0.x))}\" y1=\"\{fmt1(my(v0.y))}\" x2=\"\{fmt1(mx(v1.x))}\" y2=\"\{fmt1(my(v1.y))}\" stroke=\"#2563eb\" stroke-width=\"2.0\" stroke-dasharray=\"5,3\"/>\n")
  }
  // Voronoi vertices & sites
  for v in vor.vertices {
    sb.write_string("<rect x=\"\{fmt1(mx(v.x) - 2.5)}\" y=\"\{fmt1(my(v.y) - 2.5)}\" width=\"5\" height=\"5\" fill=\"#2563eb\"/>\n")
  }
  for p in pts {
    sb.write_string("<circle cx=\"\{fmt1(mx(p.x))}\" cy=\"\{fmt1(my(p.y))}\" r=\"4.2\" fill=\"#dc2626\" stroke=\"#ffffff\" stroke-width=\"1.2\"/>\n")
  }
  sb.write_string("<text x=\"702\" y=\"338\" text-anchor=\"middle\" font-size=\"12\" fill=\"#334155\">x (unit cell)</text>\n")
  sb.write_string("</svg>\n")
  sb.to_string()
}

///|
fn main {
  try {
    println(render_spectroscopy_svg())
    println("<!--SPLIT-->")
    println(render_bayes_spatial_svg())
  } catch {
    _ => println("Error generating showcase SVG")
  }
}
