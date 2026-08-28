#!/usr/bin/env python3
"""
Precompute SuperPoint vs MASt3R comparison visualizations for all failed queries.
Saves to /mnt/data/UNav-IO/data/test/web/comparisons/
"""
import sys, os, json, glob, time
import cv2
import numpy as np
import torch

sys.path.insert(0, '/home/unav/Desktop/unav')
sys.path.insert(0, '/home/unav/Desktop/mast3r')

from unav.config import UNavConfig
from unav.localizer.localizer import UNavLocalizer

TRIALS_ROOT = '/mnt/data/UNav-IO/data/trials/2'
OUT_ROOT = '/home/unav/Desktop/unav-run/web/comparisons'
os.makedirs(OUT_ROOT, exist_ok=True)

# ─── Initialize both matchers ───
print("Loading SuperPoint localizer...")
sp_config = UNavConfig(
    data_final_root='/mnt/data/UNav-IO/data',
    places={'New_York_University': {'Langone': ['17_floor']}},
    global_descriptor_model='DinoV2Salad',
    local_feature_model='superpoint+lightglue',
)
sp_localizer = UNavLocalizer(sp_config.localizer_config)
sp_localizer.load_maps_and_features()

print("\nLoading MASt3R localizer...")
m_config = UNavConfig(
    data_final_root='/mnt/data/UNav-IO/data',
    places={'New_York_University': {'Langone': ['17_floor']}},
    global_descriptor_model='DinoV2Salad',
    local_feature_model='mast3r',
)
m_localizer = UNavLocalizer(m_config.localizer_config)
m_localizer.load_maps_and_features()


def draw_match_viz(query_path, db_path, kp_q, kp_d, n_inliers, method_name):
    """Draw match visualization and return image."""
    q_img = cv2.imread(query_path)
    d_img = cv2.imread(db_path)
    if q_img is None or d_img is None:
        return None

    TARGET_H = 500
    qh, qw = q_img.shape[:2]
    dh, dw = d_img.shape[:2]
    qs = TARGET_H / qh
    ds = TARGET_H / dh
    q_r = cv2.resize(q_img, (int(qw*qs), TARGET_H))
    d_r = cv2.resize(d_img, (int(dw*ds), TARGET_H))

    if kp_q is not None and len(kp_q) > 0:
        n_show = min(100, len(kp_q))
        kp1 = [cv2.KeyPoint(float(kp_q[i,0]*qs), float(kp_q[i,1]*qs), 5) for i in range(n_show)]
        kp2 = [cv2.KeyPoint(float(kp_d[i,0]*ds), float(kp_d[i,1]*ds), 5) for i in range(n_show)]
        dmatches = [cv2.DMatch(j,j,0) for j in range(n_show)]
        out = cv2.drawMatches(q_r, kp1, d_r, kp2, dmatches, None,
                              matchColor=(0,255,0),
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    else:
        # No matches — just concat with red X
        w1 = q_r.shape[1]
        w2 = d_r.shape[1]
        out = np.zeros((TARGET_H, w1+w2, 3), dtype=np.uint8)
        out[:, :w1] = q_r
        out[:, w1:] = d_r
        cv2.putText(out, "NO MATCHES", (w1//2-80, TARGET_H//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)

    # Add label
    cv2.putText(out, f"{method_name}: {n_inliers} inliers", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    return out


def run_superpoint_on_query(query_path, localizer):
    """Run SuperPoint pipeline on a query, return (kp_q, kp_d, n_inliers, db_name)."""
    img = cv2.imread(query_path)
    if img is None:
        return None, None, 0, None, False

    global_feat, local_feat = localizer.extract_query_features(img)
    top_candidates = localizer.vpr_retrieve(global_feat, top_k=50)
    if not top_candidates:
        return None, None, 0, None, False

    candidates_data = localizer.get_candidates_data(top_candidates)
    best_key, pnp_pairs, results = localizer.batch_local_matching_and_ransac(local_feat, candidates_data)

    if best_key is None or not results:
        # Get best VPR candidate for viz
        best_cand = top_candidates[0]
        db_name = best_cand[1]
        return None, None, 0, db_name, False

    best_r = max(results, key=lambda r: r.get("inliers", 0))
    n_inliers = best_r.get("inliers", 0)
    db_name = best_r["ref_image_name"]

    # Get keypoints for viz
    if "image_points" in best_r and "object_points" in best_r:
        kp_q = best_r["image_points"]
        # We don't have DB 2D points directly from SuperPoint results
        # Just show query points
        return kp_q, None, n_inliers, db_name, True
    return None, None, n_inliers, db_name, True


def run_mast3r_on_query(query_path, localizer, top_candidates, candidates_data):
    """Run MASt3R on a query, return (kp_q, kp_d, n_inliers, db_name, success)."""
    best_key, pnp_pairs, results = localizer.batch_local_matching_and_ransac(
        None, candidates_data, query_img_path=query_path
    )

    if best_key is None or not results:
        if top_candidates:
            return None, None, 0, top_candidates[0][1], False
        return None, None, 0, None, False

    best_r = max(results, key=lambda r: r.get("inliers", 0))
    n_inliers = best_r.get("inliers", 0)
    db_name = best_r["ref_image_name"]

    # Get raw MASt3R matches for viz
    place, building, floor = best_key
    db_path = f'/mnt/data/UNav-IO/data/{place}/{building}/{floor}/perspectives/{db_name}'
    q2d, d2d, conf = localizer.local_matcher.match_pair(query_path, db_path)

    return q2d, d2d, n_inliers, db_name, True


# ─── Collect all failed queries ───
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
                tid = os.path.basename(trial_dir)
                seq = qdata.get('seq', 0)
                top_cands = [c for c in srv.get('top_candidates', [])
                             if c[0] == ['New_York_University', 'Langone', '17_floor']]
                failed_queries.append({
                    'trial': tid,
                    'seq': seq,
                    'query_path': jpeg,
                    'top_candidates': top_cands,
                })

print(f"\nFound {len(failed_queries)} failed queries.\n")

# ─── Process each ───
manifest = []
for i, fq in enumerate(failed_queries):
    trial_short = fq['trial'][-12:]
    seq = fq['seq']
    print(f"[{i+1}/{len(failed_queries)}] {trial_short} Q{seq}")

    query_path = fq['query_path']
    img = cv2.imread(query_path)
    if img is None:
        continue

    # SuperPoint
    t0 = time.time()
    global_feat, local_feat = sp_localizer.extract_query_features(img)
    top_candidates = sp_localizer.vpr_retrieve(global_feat, top_k=50)
    candidates_data = sp_localizer.get_candidates_data(top_candidates)

    sp_best_key, sp_pnp, sp_results = sp_localizer.batch_local_matching_and_ransac(
        local_feat, candidates_data
    )
    sp_time = time.time() - t0

    sp_success = sp_best_key is not None and bool(sp_results)
    sp_inliers = sum(r.get("inliers", 0) for r in (sp_results or []) if isinstance(r, dict))
    sp_db_name = None
    if sp_results:
        sp_best_r = max(sp_results, key=lambda r: r.get("inliers", 0))
        sp_db_name = sp_best_r.get("ref_image_name")
    elif top_candidates:
        sp_db_name = top_candidates[0][1]

    # MASt3R (reuse same VPR candidates)
    t0 = time.time()
    m_best_key, m_pnp, m_results = m_localizer.batch_local_matching_and_ransac(
        None, candidates_data, query_img_path=query_path
    )
    m_time = time.time() - t0

    m_success = m_best_key is not None and bool(m_results)
    m_inliers = sum(r.get("inliers", 0) for r in (m_results or []) if isinstance(r, dict))
    m_db_name = None
    m_q2d = m_d2d = None
    if m_results:
        m_best_r = max(m_results, key=lambda r: r.get("inliers", 0))
        m_db_name = m_best_r.get("ref_image_name")
        # Get raw matches for viz
        if m_best_key:
            place, building, floor = m_best_key
            m_db_path = f'/mnt/data/UNav-IO/data/{place}/{building}/{floor}/perspectives/{m_db_name}'
            m_q2d, m_d2d, m_conf = m_localizer.local_matcher.match_pair(query_path, m_db_path)
    elif top_candidates:
        m_db_name = top_candidates[0][1]

    # Determine which DB image to show for SuperPoint (use same as MASt3R if SP failed)
    viz_db_name = sp_db_name or m_db_name or (top_candidates[0][1] if top_candidates else None)
    if viz_db_name is None:
        continue

    # Find DB path
    db_path = None
    for cand in top_candidates:
        if cand[1] == viz_db_name and cand[0] == ['New_York_University', 'Langone', '17_floor']:
            p, b, fl = cand[0]
            db_path = f'/mnt/data/UNav-IO/data/{p}/{b}/{fl}/perspectives/{viz_db_name}'
            break
    if db_path is None and top_candidates:
        p, b, fl = top_candidates[0][0]
        viz_db_name = top_candidates[0][1]
        db_path = f'/mnt/data/UNav-IO/data/{p}/{b}/{fl}/perspectives/{viz_db_name}'

    # Draw SuperPoint viz
    sp_kp_q = None
    if sp_results:
        sp_best_r = max(sp_results, key=lambda r: r.get("inliers", 0))
        if "image_points" in sp_best_r:
            sp_kp_q = sp_best_r["image_points"]

    sp_viz = draw_match_viz(query_path, db_path, sp_kp_q, sp_kp_q, sp_inliers, "SuperPoint")

    # Draw MASt3R viz
    m_viz_db = db_path
    if m_db_name and m_best_key:
        p, b, fl = m_best_key
        m_viz_db = f'/mnt/data/UNav-IO/data/{p}/{b}/{fl}/perspectives/{m_db_name}'
    m_viz = draw_match_viz(query_path, m_viz_db, m_q2d, m_d2d, m_inliers, "MASt3R")

    # Save images
    entry_id = f"{fq['trial']}_q{seq:04d}"
    if sp_viz is not None:
        cv2.imwrite(f"{OUT_ROOT}/{entry_id}_sp.jpg", sp_viz, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if m_viz is not None:
        cv2.imwrite(f"{OUT_ROOT}/{entry_id}_mast3r.jpg", m_viz, [cv2.IMWRITE_JPEG_QUALITY, 85])

    # Save query image thumbnail
    q_thumb = cv2.resize(img, (360, 480)) if img.shape[0] > img.shape[1] else cv2.resize(img, (480, 360))
    cv2.imwrite(f"{OUT_ROOT}/{entry_id}_query.jpg", q_thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])

    manifest.append({
        'id': entry_id,
        'trial': fq['trial'],
        'seq': seq,
        'sp_success': sp_success,
        'sp_inliers': sp_inliers,
        'sp_db': sp_db_name,
        'sp_time_ms': int(sp_time * 1000),
        'm_success': m_success,
        'm_inliers': m_inliers,
        'm_db': m_db_name,
        'm_time_ms': int(m_time * 1000),
    })

    sp_tag = f"SP:{sp_inliers}" if sp_success else "SP:FAIL"
    m_tag = f"M3R:{m_inliers}" if m_success else "M3R:FAIL"
    print(f"  {sp_tag} | {m_tag}")

# Save manifest
manifest_path = f"{OUT_ROOT}/manifest.json"
with open(manifest_path, 'w') as f:
    json.dump(manifest, f, indent=2)
print(f"\nSaved {len(manifest)} entries to {manifest_path}")
