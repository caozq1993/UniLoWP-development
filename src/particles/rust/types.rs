#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn magnitude_squared(self) -> f64 {
        self.x * self.x + self.y * self.y + self.z * self.z
    }

    #[inline]
    pub fn magnitude(self) -> f64 {
        self.magnitude_squared().sqrt()
    }

    #[inline]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    #[inline]
    pub fn cross(self, other: Self) -> Self {
        Self {
            x: self.y * other.z - self.z * other.y,
            y: self.z * other.x - self.x * other.z,
            z: self.x * other.y - self.y * other.x,
        }
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let m = self.magnitude();
        if m > 1.0e-300 {
            self * (1.0 / m)
        } else {
            Self::default()
        }
    }

    #[inline]
    pub fn active(self, dim: i32) -> Self {
        if dim >= 3 {
            self
        } else {
            Self {
                x: self.x,
                y: self.y,
                z: 0.0,
            }
        }
    }
}

impl std::ops::AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, other: Self) {
        self.x += other.x;
        self.y += other.y;
        self.z += other.z;
    }
}

impl std::ops::SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, other: Self) {
        self.x -= other.x;
        self.y -= other.y;
        self.z -= other.z;
    }
}

impl std::ops::Add for Vec3 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            z: self.z + rhs.z,
        }
    }
}

impl std::ops::Neg for Vec3 {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }
}

impl std::ops::Mul<f64> for Vec3 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: f64) -> Self::Output {
        Self {
            x: self.x * rhs,
            y: self.y * rhs,
            z: self.z * rhs,
        }
    }
}

impl std::ops::Sub for Vec3 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
        }
    }
}

/// Conserved state `(rho, rho*Ux, rho*Uy, rho*Uz, rho*E)`.
/// Layout matches C++ `wpd::ConservedState` (5 doubles).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Conserved {
    pub rho: f64,
    pub mx: f64,
    pub my: f64,
    pub mz: f64,
    pub rho_e: f64,
}

impl Conserved {
    #[inline]
    pub fn momentum(self) -> Vec3 {
        Vec3::new(self.mx, self.my, self.mz)
    }
}

/// Symmetric pressure/flux tensor layout matching C++ `wpd::SymTensor`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SymTensor {
    pub xx: f64,
    pub yy: f64,
    pub zz: f64,
    pub xy: f64,
    pub xz: f64,
    pub yz: f64,
}

/// Relaxation target G of one cell (`rho, U, T, q`); gas constants live in
/// the global `Config` rather than being duplicated per cell.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RelaxTarget {
    pub rho: f64,
    pub ux: f64,
    pub uy: f64,
    pub uz: f64,
    pub temperature: f64,
    pub qx: f64,
    pub qy: f64,
    pub qz: f64,
}

impl RelaxTarget {
    #[inline]
    pub fn velocity(self) -> Vec3 {
        Vec3::new(self.ux, self.uy, self.uz)
    }

    #[inline]
    pub fn heat_flux(self) -> Vec3 {
        Vec3::new(self.qx, self.qy, self.qz)
    }

    pub fn is_valid(self) -> bool {
        self.rho > 0.0
            && self.rho.is_finite()
            && self.temperature > 0.0
            && self.temperature.is_finite()
    }
}

/// Per-cell limited gradient of `(rho, T, Ux, Uy, Uz)` (`CellGradient` in C++).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CellGradient {
    pub rho: Vec3,
    pub t: Vec3,
    pub u0: Vec3,
    pub u1: Vec3,
    pub u2: Vec3,
}
