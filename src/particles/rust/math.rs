extern "C" {
    #[link_name = "erfc"]
    fn c_erfc(x: f64) -> f64;
}

#[inline]
pub fn erfc(x: f64) -> f64 {
    unsafe { c_erfc(x) }
}

#[inline]
pub fn phi(a: f64) -> f64 {
    0.3989422804014327 * (-0.5 * a * a).exp()
}

#[inline]
pub fn normal_cdf(a: f64) -> f64 {
    0.5 * erfc(-a / 2.0_f64.sqrt())
}

pub const TWO_PI_SQRT: f64 = 2.5066282746310002;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_distribution_reference_values() {
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-15);
        assert!((phi(0.0) - 0.3989422804014327).abs() < 1e-15);
        for x in [0.5, 1.0, 2.0] {
            assert!((normal_cdf(-x) - (1.0 - normal_cdf(x))).abs() < 1e-14);
        }
    }
}
