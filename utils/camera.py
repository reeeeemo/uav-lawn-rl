import numpy as np

class Camera:
    """Class that mimics a camera.
    
    Args:
        offset: position from local body frame to the camera
        tx, ty: half_w / half_h of image plane at unit depth
        min_sin: sin of far-range visibility cutoff (rejects shallow views)
        px_sigma: std dev of detectior's pixel localization error
        M: camera rotation, rows are [right, down, forward]
    """
    def __init__(self, 
                 fx=87.0,
                 fy=58.0,
                 tilt_deg=45.0,
                 offset=(0.0, 0.0, 0.15),
                 min_grazing_deg=10.0,
                 px_sigma=1.0,
                 rows_px=480,
                 cols_px=848
                 ):
        self.offset = np.array(offset, dtype=np.float32)
        self.tx, self.ty = np.tan(np.radians(fx/2)), np.tan(np.radians(fy/2))
        self.min_sin = np.sin(np.radians(min_grazing_deg))
        self.px_sigma = px_sigma
        self.max_range = 15.0  # m
        self.tilt_degree = tilt_deg
        
        # camera intrinsics mat
        self.K = np.array([
            [(cols_px/2)/self.tx, 0, cols_px/2],
            [0, (rows_px/2)/self.ty, rows_px/2],
            [0, 0, 1]
        ])
        self.K_inv = np.linalg.inv(self.K)
        
        # convert cam mat to [right, down, forward]
        t = np.radians(tilt_deg)
        f = np.array([np.cos(t), 0.0, np.sin(t)])
        r = np.array([0.0, 1.0, 0.0])
        self.M = np.stack([r, np.cross(f, r), f])
        
    def visible(self, pos, R, pts, obj_xy_world, tree_radius=0.5):
        """Point to camera projection via pinhole model, then return if in FOV range.
        
            Includes whether an object (tree) is blocking LOS using world coordinates.
        """
        p_cam = pos + R @ self.offset
        dist_line = pts - p_cam
        cam_frame_line = (self.M @ R.T @ dist_line.T).T
        in_frustum = (
            (cam_frame_line[:, 2] > 0)
            & (np.abs(cam_frame_line[:, 0]) <= self.tx*cam_frame_line[:, 2])
            & (np.abs(cam_frame_line[:, 1]) <= self.ty*cam_frame_line[:, 2])
        )
        
        # angle between line of sight and ground, too close increases error dramatically.
        dist = np.linalg.norm(dist_line, axis=1)
        grazing = dist_line[:, 2] / dist

        ok = in_frustum & (grazing >= self.min_sin) & (dist <= self.max_range)

        line = dist_line[ok][:, None, :2]
        tree_xy  = obj_xy_world[:, :2]
        near = np.linalg.norm(tree_xy - p_cam[:2], axis=1) <= self.max_range
        to_tree = tree_xy[near][None] - p_cam[:2]
        t = (to_tree * line).sum(-1) / (line * line).sum(-1)
        closest = line * np.clip(t, 0, 1)[... , None]
        gap = np.linalg.norm(to_tree - closest, axis=-1)
        blocked = ((gap < tree_radius) & (t > 0) & (t < 1)).any(axis=1)

        ok[ok] = ~blocked
        return ok
    
    def measure(self, pos, R, pts):        
        """Ground truth -> observed position. Range-dependent PnP error."""
        p_cam = pos + R @ self.offset
        R_cw = self.M @ R.T  # world -> cam
        uv = self.K @ (R_cw @ (pts - p_cam).T)
        uv = (uv[:2] / uv[2]).T + np.random.normal(0, self.px_sigma, (len(pts), 2))

        # raycast to projection, pad if no obstacles
        rays = R_cw.T @ self.K_inv @ np.column_stack([uv, np.ones(len(pts))]).T
        t = (pts[:, 2] - p_cam[2]) / rays[2]  # visible guarantees each pt is in front of/below cam
        est = p_cam[:2] + (t * rays[:2]).T
        rng_m = np.linalg.norm(est - p_cam[:2], axis=1)
        return est, rng_m