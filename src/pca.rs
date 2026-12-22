//! A flat map of the embeddings: principal component analysis down to 2D.
//!
//! The vectors have hundreds of dimensions. PCA finds the two directions in
//! which the chunks differ most and uses those as the x and y axes. It keeps
//! the broad layout (which documents sit together) and loses detail, so
//! `explained` says how much of the spread the picture accounts for. Exact
//! similarities are in the rankings, never in the distances on the map.

pub struct Projection {
    mean: Vec<f64>,
    axes: [Vec<f64>; 2],
    /// Share of the total variance the two axes capture, 0 to 1.
    pub explained: f64,
    /// One point per input vector.
    pub points: Vec<[f64; 2]>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn normalize(v: &mut [f64]) -> f64 {
    let length = dot(v, v).sqrt();
    if length > 0.0 {
        v.iter_mut().for_each(|x| *x /= length);
    }
    length
}

/// The direction of greatest variance among the centred rows, ignoring
/// directions already found. Power iteration: repeatedly apply the
/// covariance and renormalise; the vector turns toward the top direction.
fn top_axis(rows: &[Vec<f64>], found: &[Vec<f64>], dims: usize) -> (Vec<f64>, f64) {
    // A fixed, non-degenerate start keeps the map the same from run to run.
    let mut axis: Vec<f64> = (0..dims).map(|i| ((i * 7919 + 13) % 31) as f64 / 31.0 - 0.5).collect();
    normalize(&mut axis);
    let mut variance = 0.0;
    for _ in 0..200 {
        let mut next = vec![0.0; dims];
        for row in rows {
            let weight = dot(row, &axis);
            for (slot, value) in next.iter_mut().zip(row) {
                *slot += weight * value;
            }
        }
        for earlier in found {
            let overlap = dot(&next, earlier);
            for (slot, value) in next.iter_mut().zip(earlier) {
                *slot -= overlap * value;
            }
        }
        let length = normalize(&mut next);
        if length == 0.0 {
            return (axis, 0.0);
        }
        let moved: f64 = next.iter().zip(&axis).map(|(a, b)| (a - b).abs()).sum();
        axis = next;
        variance = length / rows.len().max(1) as f64;
        if moved < 1e-10 {
            break;
        }
    }
    (axis, variance)
}

impl Projection {
    pub fn fit(vectors: &[Vec<f32>]) -> Option<Projection> {
        let dims = vectors.first()?.len();
        if vectors.len() < 3 || dims < 2 {
            return None;
        }
        let n = vectors.len() as f64;
        let mut mean = vec![0.0; dims];
        for v in vectors {
            for (slot, value) in mean.iter_mut().zip(v) {
                *slot += *value as f64 / n;
            }
        }
        let rows: Vec<Vec<f64>> = vectors.iter().map(|v| v.iter().zip(&mean).map(|(x, m)| *x as f64 - m).collect()).collect();
        let total: f64 = rows.iter().map(|r| dot(r, r)).sum::<f64>() / n;

        let (first, var1) = top_axis(&rows, &[], dims);
        let (second, var2) = top_axis(&rows, std::slice::from_ref(&first), dims);
        let points = rows.iter().map(|r| [dot(r, &first), dot(r, &second)]).collect();
        Some(Projection {
            mean,
            axes: [first, second],
            explained: if total > 0.0 { ((var1 + var2) / total).min(1.0) } else { 0.0 },
            points,
        })
    }

    /// Where another vector of the same model (a question) lands on the map.
    pub fn place(&self, vector: &[f64]) -> Option<[f64; 2]> {
        if vector.len() != self.mean.len() {
            return None;
        }
        let centred: Vec<f64> = vector.iter().zip(&self.mean).map(|(x, m)| x - m).collect();
        Some([dot(&centred, &self.axes[0]), dot(&centred, &self.axes[1])])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_plane_the_points_lie_in() {
        // Points spread along x (wide) and y (narrower); z is constant.
        let vectors: Vec<Vec<f32>> = (0..40)
            .map(|i| {
                let t = i as f32;
                vec![(t * 0.7).sin() * 4.0, (t * 1.3).cos() * 1.5, 2.0]
            })
            .collect();
        let map = Projection::fit(&vectors).unwrap();
        assert!(map.explained > 0.999, "explained {}", map.explained);
        // The first axis is the wide one.
        let spread = |k: usize| map.points.iter().map(|p| p[k] * p[k]).sum::<f64>();
        assert!(spread(0) > spread(1) * 3.0);
        // A known vector lands where its own point is.
        let again = map.place(&vectors[5].iter().map(|x| *x as f64).collect::<Vec<_>>()).unwrap();
        assert!((again[0] - map.points[5][0]).abs() < 1e-9 && (again[1] - map.points[5][1]).abs() < 1e-9);
    }

    #[test]
    fn too_little_data_gives_no_map() {
        assert!(Projection::fit(&[vec![1.0, 2.0], vec![2.0, 1.0]]).is_none());
        assert!(Projection::fit(&[]).is_none());
    }
}
