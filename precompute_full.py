#!/usr/bin/env python3
"""
Precompute FULL pipeline comparison: SuperPoint vs MASt3R, every step.

Steps:
  1. Query Image (same)
  2. Global Features + VPR Retrieval (same)
  3. Top-K Candidates on Floorplan (same)
  4. Local Matching (DIFFERENT: SP vs MASt3R)
  5. 2D-3D Correspondences on Floorplan (DIFFERENT)
  6. PnP Pose + Floorplan Localization (DIFFERENT, overlaid on same map)
"""
import sys, os, json, glob, time, traceback
import cv2
import numpy as np
import torch

sys.path.insert(0, '/home/unav/Desktop/unav')
sys.path.insert(0, '/home/unav/Desktop/mast3r')

from unav.config import UNavConfig
from unav.localizer.localizer import UNavLocalizer
from unav.localizer.tools.pnp import refine_pose_from_queue, transform_pose_to_floorplan

TRIALS_ROOT = '/mnt/data/UNav-IO/data/trials/2'
DATA_ROOT = '/mnt/data/UNav-IO/data'
OUT_ROOT = '/home/unav/Desktop/unav-run/web/comparisons'
os.makedirs(OUT_ROOT, exist_ok=True)

# ─── Init both localizers ───
print("Loading SuperPoint localizer...")
sp_config = UNavConfig(
    data_final_root=DATA_ROOT,
    places={'New_York_University': {'Langone': ['17_floor']}},
    global_descriptor_model='DinoV2Salad',
    local_feature_model='superpoint+lightglue',
)
sp_loc = UNavLocalizer(sp_config.localizer_config)
sp_loc.load_maps_and_features()

print("\nLoading MASt3R localizer...")
m_config = UNavConfig(
    data_final_root=DATA_ROOT,
    places={'New_York_University': {'Langone': ['17_floor']}},
    global_descriptor_model='DinoV2Salad',
    local_feature_model='mast3r',
)
m_loc = UNavLocalizer(m_config.localizer_config)
m_loc.load_maps_and_features()


def draw_keypoints(img, keypoints, scores=None, max_show=500):
    """Draw SuperPoint keypoints on image."""
    vis = img.copy()
    if keypoints is None:
        cv2.putText(vis, "No keypoints (MASt3R mode)", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)
        return vis
    kps = keypoints[:max_show]
    for i, kp in enumerate(kps):
        x, y = int(kp[0]), int(kp[1])
        cv2.circle(vis, (x, y), 3, (0, 255, 0), -1)
    cv2.putText(vis, f"{len(keypoints)} keypoints", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    return vis


def draw_vpr_candidates(floorplan_img, candidates, transform_matrix, colmap_models, top_n=10):
    """Draw VPR candidate locations on floorplan."""
    vis = floorplan_img.copy()
    for i, (map_key, img_name, score) in enumerate(candidates[:top_n]):
        frames = colmap_models.get(tuple(map_key) if isinstance(map_key, list) else map_key)
        if frames is None or img_name not in frames:
            continue
        frame = frames[img_name]
        fp = transform_pose_to_floorplan(frame['qvec'], frame['tvec'], transform_matrix)
        if fp['xy'] is not None:
            x, y = int(fp['xy'][0]), int(fp['xy'][1])
            color = (0, 255, 0) if i == 0 else (0, 200, 200)
            cv2.circle(vis, (x, y), 8 if i == 0 else 5, color, -1)
            cv2.putText(vis, f"{i+1}", (x+10, y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return vis


def draw_matches(query_path, db_path, kp_q, kp_d, n_inliers, label):
    """Draw match visualization."""
    q_img = cv2.imread(query_path)
    d_img = cv2.imread(db_path)
    if q_img is None or d_img is None:
        return None
    TH = 500
    qh, qw = q_img.shape[:2]
    dh, dw = d_img.shape[:2]
    qs, ds = TH/qh, TH/dh
    qr = cv2.resize(q_img, (int(qw*qs), TH))
    dr = cv2.resize(d_img, (int(dw*ds), TH))
    if kp_q is not None and kp_d is not None and len(kp_q) > 0:
        n = min(100, len(kp_q))
        k1 = [cv2.KeyPoint(float(kp_q[i,0]*qs), float(kp_q[i,1]*qs), 5) for i in range(n)]
        k2 = [cv2.KeyPoint(float(kp_d[i,0]*ds), float(kp_d[i,1]*ds), 5) for i in range(n)]
        dm = [cv2.DMatch(j,j,0) for j in range(n)]
        out = cv2.drawMatches(qr, k1, dr, k2, dm, None, matchColor=(0,255,0),
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    else:
        w1, w2 = qr.shape[1], dr.shape[1]
        out = np.zeros((TH, w1+w2, 3), dtype=np.uint8)
        out[:, :w1] = qr
        out[:, w1:] = dr
        cv2.putText(out, "NO MATCHES", (w1//2-80, TH//2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
    cv2.putText(out, f"{label}: {n_inliers} inliers", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    return out


def draw_floorplan_pose(floorplan_img, sp_pose, m_pose):
    """Draw both poses on same floorplan. SP=red, MASt3R=green."""
    vis = floorplan_img.copy()
    arrow_len = 50
    for pose, color, label in [(sp_pose, (0,0,255), "SP"), (m_pose, (0,255,0), "M3R")]:
        if pose is None or pose.get('xy') is None:
            continue
        x, y = int(pose['xy'][0]), int(pose['xy'][1])
        ang = pose.get('ang', 0)
        cv2.circle(vis, (x, y), 12, color, -1)
        dx = int(arrow_len * np.cos(np.radians(ang)))
        dy = int(arrow_len * np.sin(np.radians(ang)))
        cv2.arrowedLine(vis, (x, y), (x+dx, y+dy), color, 3, tipLength=0.3)
        cv2.putText(vis, label, (x+15, y-15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    # Legend
    cv2.putText(vis, "Red=SuperPoint  Green=MASt3R", (10, vis.shape[0]-20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    return vis


# ─── Collect failed queries ───
failed_queries = []
for trial_dir in sorted(glob.glob(f'{TRIALS_ROOT}/trial_*')):
    queries_dir = os.path.join(trial_dir, 'queries')
    if not os.path.isdir(queries_dir):
        continue
    for qj in sorted(glob.glob(f'{queries_dir}/*.json')):
        with open(qj) as f:
            qdata = json.load(f)
        srv = qdata.get('server', {})
        if not srv.get('success', True):
            jpeg = qj.replace('.json', '.jpg')
            if os.path.exists(jpeg):
                failed_queries.append({
                    'trial': os.path.basename(trial_dir),
                    'seq': qdata.get('seq', 0),
                    'query_path': jpeg,
                })

print(f"\n{len(failed_queries)} failed queries.\n")

# Load floorplan
fp_path = f'{DATA_ROOT}/New_York_University/Langone/17_floor/floorplan.png'
floorplan_base = cv2.imread(fp_path)
tm_key = ('New_York_University', 'Langone', '17_floor')
transform_matrix = sp_loc.transform_matrices.get(tm_key)

manifest = []

for i, fq in enumerate(failed_queries):
    entry_id = f"{fq['trial']}_q{fq['seq']:04d}"
    trial_short = fq['trial'][-12:]
    print(f"[{i+1}/{len(failed_queries)}] {trial_short} Q{fq['seq']}")

    try:
        query_path = fq['query_path']
        img = cv2.imread(query_path)
        if img is None:
            continue

        # ── Step 1: Query image thumbnail ──
        h, w = img.shape[:2]
        scale = 600 / max(h, w)
        thumb = cv2.resize(img, (int(w*scale), int(h*scale)))
        cv2.imwrite(f"{OUT_ROOT}/{entry_id}_s1_query.jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])

        # ── Step 2: Extract features (shared) ──
        global_feat, local_feat = sp_loc.extract_query_features(img)

        # SuperPoint keypoints viz
        if local_feat is not None and 'keypoints' in local_feat:
            kp_viz = draw_keypoints(thumb, local_feat['keypoints'] * scale)
            cv2.imwrite(f"{OUT_ROOT}/{entry_id}_s2_keypoints.jpg", kp_viz, [cv2.IMWRITE_JPEG_QUALITY, 85])

        # ── Step 3: VPR retrieval (shared) ──
        top_candidates = sp_loc.vpr_retrieve(global_feat, top_k=50)
        if floorplan_base is not None and transform_matrix is not None:
            vpr_viz = draw_vpr_candidates(floorplan_base, top_candidates, transform_matrix, sp_loc.all_colmap_models)
            cv2.imwrite(f"{OUT_ROOT}/{entry_id}_s3_vpr.jpg", vpr_viz, [cv2.IMWRITE_JPEG_QUALITY, 85])

        # ── Step 4: Load candidates (shared) ──
        candidates_data = sp_loc.get_candidates_data(top_candidates)

        # ── Step 5: SuperPoint matching ──
        sp_best_key, sp_pnp, sp_results = sp_loc.batch_local_matching_and_ransac(local_feat, candidates_data)
        sp_success = sp_best_key is not None and bool(sp_results)
        sp_inliers = sum(r.get("inliers", 0) for r in (sp_results or []) if isinstance(r, dict))

        sp_db_name = None
        sp_match_viz = None
        if sp_results:
            sp_best_r = max(sp_results, key=lambda r: r.get("inliers", 0))
            sp_db_name = sp_best_r.get("ref_image_name")
            kp_q = sp_best_r.get("image_points")
            p, b, fl = sp_best_key
            db_path = f'/mnt/data/UNav-IO/data/{p}/{b}/{fl}/perspectives/{sp_db_name}'
            sp_match_viz = draw_matches(query_path, db_path, kp_q, kp_q, sp_inliers, "SuperPoint")
        else:
            # Show failed with top VPR candidate
            if top_candidates:
                p, b, fl = top_candidates[0][0]
                db_name = top_candidates[0][1]
                db_path = f'/mnt/data/UNav-IO/data/{p}/{b}/{fl}/perspectives/{db_name}'
                sp_match_viz = draw_matches(query_path, db_path, None, None, 0, "SuperPoint")

        if sp_match_viz is not None:
            cv2.imwrite(f"{OUT_ROOT}/{entry_id}_s5_match_sp.jpg", sp_match_viz, [cv2.IMWRITE_JPEG_QUALITY, 85])

        # ── Step 5: MASt3R matching ──
        m_best_key, m_pnp, m_results = m_loc.batch_local_matching_and_ransac(
            None, candidates_data, query_img_path=query_path
        )
        m_success = m_best_key is not None and bool(m_results)
        m_inliers = sum(r.get("inliers", 0) for r in (m_results or []) if isinstance(r, dict))

        m_db_name = None
        if m_results:
            m_best_r = max(m_results, key=lambda r: r.get("inliers", 0))
            m_db_name = m_best_r.get("ref_image_name")
            p, b, fl = m_best_key
            m_db_path = f'/mnt/data/UNav-IO/data/{p}/{b}/{fl}/perspectives/{m_db_name}'
            m_q2d, m_d2d, m_conf = m_loc.local_matcher.match_pair(query_path, m_db_path)
            m_match_viz = draw_matches(query_path, m_db_path, m_q2d, m_d2d, m_inliers, "MASt3R")
        else:
            if top_candidates:
                p, b, fl = top_candidates[0][0]
                db_name = top_candidates[0][1]
                db_path = f'/mnt/data/UNav-IO/data/{p}/{b}/{fl}/perspectives/{db_name}'
                m_match_viz = draw_matches(query_path, db_path, None, None, 0, "MASt3R")
            else:
                m_match_viz = None

        if m_match_viz is not None:
            cv2.imwrite(f"{OUT_ROOT}/{entry_id}_s5_match_m3r.jpg", m_match_viz, [cv2.IMWRITE_JPEG_QUALITY, 85])

        # ── Step 6: PnP + Floorplan ──
        sp_fp = None
        if sp_success and sp_pnp['image_points'].shape[0] >= 6:
            try:
                sp_refine = refine_pose_from_queue(sp_pnp, img.shape, {})
                if sp_refine['success'] and transform_matrix is not None:
                    sp_fp = transform_pose_to_floorplan(sp_refine['qvec'], sp_refine['tvec'], transform_matrix)
            except:
                pass

        m_fp = None
        if m_success and m_pnp['image_points'].shape[0] >= 6:
            try:
                m_refine = refine_pose_from_queue(m_pnp, img.shape, {})
                if m_refine['success'] and transform_matrix is not None:
                    m_fp = transform_pose_to_floorplan(m_refine['qvec'], m_refine['tvec'], transform_matrix)
            except:
                pass

        if floorplan_base is not None:
            fp_viz = draw_floorplan_pose(floorplan_base, sp_fp, m_fp)
            cv2.imwrite(f"{OUT_ROOT}/{entry_id}_s6_floorplan.jpg", fp_viz, [cv2.IMWRITE_JPEG_QUALITY, 85])

        # ── Manifest entry ──
        entry = {
            'id': entry_id,
            'trial': fq['trial'],
            'seq': fq['seq'],
            'sp_success': sp_success,
            'sp_inliers': sp_inliers,
            'sp_db': sp_db_name,
            'sp_fp': {'xy': sp_fp['xy'].tolist(), 'ang': sp_fp['ang']} if sp_fp and sp_fp.get('xy') is not None else None,
            'm_success': m_success,
            'm_inliers': m_inliers,
            'm_db': m_db_name,
            'm_fp': {'xy': m_fp['xy'].tolist(), 'ang': m_fp['ang']} if m_fp and m_fp.get('xy') is not None else None,
            'steps': {
                's1_query': f"{entry_id}_s1_query.jpg",
                's2_keypoints': f"{entry_id}_s2_keypoints.jpg",
                's3_vpr': f"{entry_id}_s3_vpr.jpg",
                's5_match_sp': f"{entry_id}_s5_match_sp.jpg",
                's5_match_m3r': f"{entry_id}_s5_match_m3r.jpg",
                's6_floorplan': f"{entry_id}_s6_floorplan.jpg",
            }
        }
        manifest.append(entry)

        sp_tag = f"SP:{sp_inliers}" if sp_success else "SP:FAIL"
        m_tag = f"M3R:{m_inliers}" if m_success else "M3R:FAIL"
        sp_loc_str = f"({sp_fp['xy'][0]:.0f},{sp_fp['xy'][1]:.0f})" if sp_fp and sp_fp.get('xy') is not None else "N/A"
        m_loc_str = f"({m_fp['xy'][0]:.0f},{m_fp['xy'][1]:.0f})" if m_fp and m_fp.get('xy') is not None else "N/A"
        print(f"  {sp_tag} loc={sp_loc_str} | {m_tag} loc={m_loc_str}")

    except Exception as e:
        print(f"  ERROR: {e}")
        traceback.print_exc()
        continue

# Save manifest
with open(f"{OUT_ROOT}/manifest.json", 'w') as f:
    json.dump(manifest, f, indent=2)
print(f"\nDone: {len(manifest)} entries saved to {OUT_ROOT}/manifest.json")
