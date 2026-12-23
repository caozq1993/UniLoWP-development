use crate::types::Vec3;

/// Face-local orthonormal frame: e[0] = outward unit normal, e[1..] tangential.
/// Mirrors `wpd::faceFrame` in `numerics/kineticModel.H`.
pub fn face_frame(normal: Vec3, dim: i32, plane_normal: Vec3) -> [Vec3; 3] {
    let mut e = [Vec3::default(); 3];
    e[0] = normal;
    if dim == 2 {
        e[1] = plane_normal.cross(normal).normalized();
    } else if dim >= 3 {
        let mut axis_idx = 0usize;
        let mut min_abs = f64::INFINITY;
        for d in 0..3 {
            let value = normal[d as usize].abs();
            if value < min_abs {
                min_abs = value;
                axis_idx = d as usize;
            }
        }
        let mut axis = Vec3::default();
        axis[axis_idx] = 1.0;
        e[1] = axis.cross(normal).normalized();
        e[2] = normal.cross(e[1]);
    }
    e
}

impl std::ops::Index<usize> for Vec3 {
    type Output = f64;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        match index {
            0 => &self.x,
            1 => &self.y,
            _ => &self.z,
        }
    }
}

impl std::ops::IndexMut<usize> for Vec3 {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        match index {
            0 => &mut self.x,
            1 => &mut self.y,
            _ => &mut self.z,
        }
    }
}
