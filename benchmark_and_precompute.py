#!/usr/bin/env python3
"""
Benchmark MASt3R (optimized) vs SuperPoint, then regenerate web comparison data with timings.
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

# Clear old files
for f in glob.glob(f'{OUT_ROOT}/*.jpg') + glob.glob(f'{OUT_ROOT}/*.json'):
    os.remove(f)

# Init both localizers
print("Loading SuperPoint localizer...")
sp_config = UNavConfig(data_final_root=DATA_ROOT,
    places={'New_York_University': {'Langone': ['17_floor']}},
    global_descriptor_model='DinoV2Salad', local_feature_model='superpoint+lightglue')
sp_loc = UNavLocalizer(sp_config.localizer_config)
sp_loc.load_maps_and_features()

print("\nLoading MASt3R localizer...")
m_config = UNavConfig(data_final_root=DATA_ROOT,
    places={'New_York_University': {'Langone': ['17_floor']}},
    global_descriptor_model='DinoV2Salad', local_feature_model='mast3r')
m_loc = UNavLocalizer(m_config.localizer_config)
m_loc.load_maps_and_features()

# Warmup MASt3R (torch.compile needs first run)
print("\nWarming up MASt3R (torch.compile)...")
warmup_img = glob.glob(f'{TRIALS_ROOT}/trial_*/queries/q_0001.jpg')
if warmup_img:
    _img = cv2.imread(warmup_img[0])
    _gf, _ = m_loc.extract_query_features(_img)
    _tc = m_loc.vpr_retrieve(_gf, top_k=3)
    _cd = m_loc.get_candidates_data(_tc)
    m_loc.batch_local_matching_and_ransac(None, _cd, query_img_path=warmup_img[0])
    print("Warmup done.\n")

fp_base = cv2.imread(f'{DATA_ROOT}/New_York_University/Langone/17_floor/floorplan.png')
tm_key = ('New_York_University', 'Langone', '17_floor')
transform_matrix = sp_loc.transform_matrices.get(tm_key)


def draw_keypoints(img, kps, scale=1.0):
    vis = img.copy()
    if kps is None:
        cv2.putText(vis, "MASt3R: no separate keypoints", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
        return vis
    for kp in kps[:500]:
        cv2.circle(vis, (int(kp[0]*scale), int(kp[1]*scale)), 3, (0,255,0), -1)
    cv2.putText(vis, f"{len(kps)} keypoints", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    return vis


def draw_matches(query_path, db_path, kp_q, kp_d, n_inliers, label):
    q = cv2.imread(query_path)
    d = cv2.imread(db_path)
    if q is None or d is None: return None
    TH = 500
    qh, qw = q.shape[:2]; dh, dw = d.shape[:2]
    qs, ds = TH/qh, TH/dh
    qr = cv2.resize(q, (int(qw*qs), TH)); dr = cv2.resize(d, (int(dw*ds), TH))
    if kp_q is not None and kp_d is not None and len(kp_q) > 0:
        n = min(100, len(kp_q))
        k1 = [cv2.KeyPoint(float(kp_q[i,0]*qs), float(kp_q[i,1]*qs), 5) for i in range(n)]
        k2 = [cv2.KeyPoint(float(kp_d[i,0]*ds), float(kp_d[i,1]*ds), 5) for i in range(n)]
        dm = [cv2.DMatch(j,j,0) for j in range(n)]
        out = cv2.drawMatches(qr, k1, dr, k2, dm, None, matchColor=(0,255,0),
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    else:
        w1, w2 = qr.shape[1], dr.shape[1]
        out = np.zeros((TH, w1+w2, 3), dtype=np.uint8); out[:,:w1]=qr; out[:,w1:]=dr
        cv2.putText(out, "NO MATCHES", (w1//2-80, TH//2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
    cv2.putText(out, f"{label}: {n_inliers} inliers", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    return out


def draw_floorplan(sp_fp, m_fp):
    vis = fp_base.copy()
    for pose, color, label in [(sp_fp, (0,0,255), "SP"), (m_fp, (0,255,0), "M3R")]:
        if pose is None or pose.get('xy') is None: continue
        x, y = int(pose['xy'][0]), int(pose['xy'][1])
        ang = pose.get('ang', 0)
        cv2.circle(vis, (x, y), 12, color, -1)
        dx = int(50 * np.cos(np.radians(ang))); dy = int(50 * np.sin(np.radians(ang)))
        cv2.arrowedLine(vis, (x, y), (x+dx, y+dy), color, 3, tipLength=0.3)
        cv2.putText(vis, label, (x+15, y-15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(vis, "Red=SuperPoint  Green=MASt3R", (10, vis.shape[0]-20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)
    return vis


def draw_vpr(candidates):
    vis = fp_base.copy()
    frames = sp_loc.all_colmap_models.get(tm_key, {})
    for i, cand in enumerate(candidates[:10]):
        mk = tuple(cand[0]) if isinstance(cand[0], list) else cand[0]
        name = cand[1]
        if name not in frames: continue
        frame = frames[name]
        fp = transform_pose_to_floorplan(frame['qvec'], frame['tvec'], transform_matrix)
        if fp['xy'] is None: continue
        x, y = int(fp['xy'][0]), int(fp['xy'][1])
        t = i / 10.0
        color = (int(50-t*50), int(180-t*130), 255)  # warm: orange→red
        r = 10 if i == 0 else 6
        cv2.circle(vis, (x, y), r, color, -1)
        cv2.circle(vis, (x, y), r, (0,0,0), 1)
        if i < 3: cv2.putText(vis, f"{i+1}", (x+12, y+5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
    return vis


# Collect failed queries
failed_queries = []
for td in sorted(glob.glob(f'{TRIALS_ROOT}/trial_*')):
    qdir = os.path.join(td, 'queries')
    if not os.path.isdir(qdir): continue
    for qj in sorted(glob.glob(f'{qdir}/*.json')):
        with open(qj) as f: qdata = json.load(f)
        srv = qdata.get('server', {})
        if not srv.get('success', True):
            jpeg = qj.replace('.json', '.jpg')
            if os.path.exists(jpeg):
                failed_queries.append({
                    'trial': os.path.basename(td), 'seq': qdata.get('seq', 0),
                    'query_path': jpeg, 'top_candidates': srv.get('top_candidates', []),
                })

print(f"{len(failed_queries)} failed queries.\n")

manifest = []
for i, fq in enumerate(failed_queries):
    eid = f"{fq['trial']}_q{fq['seq']:04d}"
    print(f"[{i+1}/{len(failed_queries)}] {fq['trial'][-12:]} Q{fq['seq']}")
    try:
        img = cv2.imread(fq['query_path'])
        if img is None: continue

        # Step 1: Query thumb
        h, w = img.shape[:2]; sc = 600/max(h,w)
        thumb = cv2.resize(img, (int(w*sc), int(h*sc)))
        cv2.imwrite(f"{OUT_ROOT}/{eid}_s1_query.jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])

        # Step 2: Extract features (shared) — timed
        t0 = time.time()
        gfeat, lfeat = sp_loc.extract_query_features(img)
        t_feat = (time.time() - t0) * 1000

        if lfeat is not None and 'keypoints' in lfeat:
            kp_viz = draw_keypoints(thumb, lfeat['keypoints'], sc)
            cv2.imwrite(f"{OUT_ROOT}/{eid}_s2_keypoints.jpg", kp_viz, [cv2.IMWRITE_JPEG_QUALITY, 85])

        # Step 3: VPR (shared) — timed
        t0 = time.time()
        top_cands = sp_loc.vpr_retrieve(gfeat, top_k=50)
        t_vpr = (time.time() - t0) * 1000

        if fp_base is not None and transform_matrix is not None:
            cv2.imwrite(f"{OUT_ROOT}/{eid}_s3_vpr.jpg", draw_vpr(top_cands), [cv2.IMWRITE_JPEG_QUALITY, 85])

        # Step 4: Load candidates (shared) — timed
        t0 = time.time()
        cands_data = sp_loc.get_candidates_data(top_cands)
        t_load = (time.time() - t0) * 1000

        # Step 5a: SuperPoint matching — timed
        t0 = time.time()
        sp_key, sp_pnp, sp_res = sp_loc.batch_local_matching_and_ransac(lfeat, cands_data)
        t_sp_match = (time.time() - t0) * 1000
        sp_ok = sp_key is not None and bool(sp_res)
        sp_inl = sum(r.get("inliers",0) for r in (sp_res or []) if isinstance(r, dict))

        sp_db = None; sp_kpq = None
        if sp_res:
            sp_br = max(sp_res, key=lambda r: r.get("inliers",0))
            sp_db = sp_br.get("ref_image_name")
            sp_kpq = sp_br.get("image_points")
        if not sp_db and top_cands:
            sp_db = top_cands[0][1]

        p,b,fl = top_cands[0][0] if top_cands else ('','','')
        sp_dbpath = f'/mnt/data/UNav-IO/data/{p}/{b}/{fl}/perspectives/{sp_db}' if sp_db else ''
        sp_viz = draw_matches(fq['query_path'], sp_dbpath, sp_kpq, sp_kpq, sp_inl, "SuperPoint")
        if sp_viz is not None:
            cv2.imwrite(f"{OUT_ROOT}/{eid}_s5_match_sp.jpg", sp_viz, [cv2.IMWRITE_JPEG_QUALITY, 85])

        # Step 5b: MASt3R matching — timed
        t0 = time.time()
        m_key, m_pnp, m_res = m_loc.batch_local_matching_and_ransac(
            None, cands_data, query_img_path=fq['query_path'])
        t_m_match = (time.time() - t0) * 1000
        m_ok = m_key is not None and bool(m_res)
        m_inl = sum(r.get("inliers",0) for r in (m_res or []) if isinstance(r, dict))

        m_db = None; m_q2d = None; m_d2d = None
        if m_res:
            m_br = max(m_res, key=lambda r: r.get("inliers",0))
            m_db = m_br.get("ref_image_name")
            if m_key:
                p2,b2,fl2 = m_key
                m_dbpath = f'/mnt/data/UNav-IO/data/{p2}/{b2}/{fl2}/perspectives/{m_db}'
                m_q2d, m_d2d, _ = m_loc.local_matcher.match_pair(fq['query_path'], m_dbpath)
        if not m_db and top_cands:
            m_db = top_cands[0][1]
            m_dbpath = f'/mnt/data/UNav-IO/data/{p}/{b}/{fl}/perspectives/{m_db}'

        m_viz = draw_matches(fq['query_path'], m_dbpath if m_db else '', m_q2d, m_d2d, m_inl, "MASt3R")
        if m_viz is not None:
            cv2.imwrite(f"{OUT_ROOT}/{eid}_s5_match_m3r.jpg", m_viz, [cv2.IMWRITE_JPEG_QUALITY, 85])

        # Step 6: PnP + floorplan — timed
        sp_fp = None; t_sp_pnp = 0
        if sp_ok and sp_pnp['image_points'].shape[0] >= 6:
            try:
                t0 = time.time()
                sr = refine_pose_from_queue(sp_pnp, img.shape, {})
                t_sp_pnp = (time.time() - t0) * 1000
                if sr['success']:
                    sp_fp = transform_pose_to_floorplan(sr['qvec'], sr['tvec'], transform_matrix)
            except: pass

        m_fp = None; t_m_pnp = 0
        if m_ok and m_pnp['image_points'].shape[0] >= 6:
            try:
                t0 = time.time()
                mr = refine_pose_from_queue(m_pnp, img.shape, {})
                t_m_pnp = (time.time() - t0) * 1000
                if mr['success']:
                    m_fp = transform_pose_to_floorplan(mr['qvec'], mr['tvec'], transform_matrix)
            except: pass

        if fp_base is not None:
            cv2.imwrite(f"{OUT_ROOT}/{eid}_s6_floorplan.jpg",
                        draw_floorplan(sp_fp, m_fp), [cv2.IMWRITE_JPEG_QUALITY, 85])

        entry = {
            'id': eid, 'trial': fq['trial'], 'seq': fq['seq'],
            'sp_success': sp_ok, 'sp_inliers': sp_inl, 'sp_db': sp_db,
            'sp_fp': {'xy': sp_fp['xy'].tolist(), 'ang': sp_fp['ang']} if sp_fp and sp_fp.get('xy') is not None else None,
            'm_success': m_ok, 'm_inliers': m_inl, 'm_db': m_db,
            'm_fp': {'xy': m_fp['xy'].tolist(), 'ang': m_fp['ang']} if m_fp and m_fp.get('xy') is not None else None,
            'timings': {
                'feat_ms': round(t_feat, 1),
                'vpr_ms': round(t_vpr, 1),
                'load_ms': round(t_load, 1),
                'sp_match_ms': round(t_sp_match, 1),
                'sp_pnp_ms': round(t_sp_pnp, 1),
                'sp_total_ms': round(t_feat + t_vpr + t_load + t_sp_match + t_sp_pnp, 1),
                'm_match_ms': round(t_m_match, 1),
                'm_pnp_ms': round(t_m_pnp, 1),
                'm_total_ms': round(t_feat + t_vpr + t_load + t_m_match + t_m_pnp, 1),
            },
            'steps': {
                's1_query': f"{eid}_s1_query.jpg",
                's2_keypoints': f"{eid}_s2_keypoints.jpg",
                's3_vpr': f"{eid}_s3_vpr.jpg",
                's5_match_sp': f"{eid}_s5_match_sp.jpg",
                's5_match_m3r': f"{eid}_s5_match_m3r.jpg",
                's6_floorplan': f"{eid}_s6_floorplan.jpg",
            }
        }
        manifest.append(entry)

        t = entry['timings']
        print(f"  SP:{sp_inl} ({t['sp_match_ms']:.0f}ms) | M3R:{m_inl} ({t['m_match_ms']:.0f}ms) | "
              f"feat:{t['feat_ms']:.0f} vpr:{t['vpr_ms']:.0f} load:{t['load_ms']:.0f}")

    except Exception as e:
        print(f"  ERROR: {e}")
        traceback.print_exc()

with open(f"{OUT_ROOT}/manifest.json", 'w') as f:
    json.dump(manifest, f, indent=2)
print(f"\nDone: {len(manifest)} entries. Manifest saved.")

# Print timing summary
if manifest:
    sp_times = [e['timings']['sp_match_ms'] for e in manifest]
    m_times = [e['timings']['m_match_ms'] for e in manifest]
    print(f"\n=== TIMING SUMMARY ===")
    print(f"SP matching: mean={np.mean(sp_times):.0f}ms, median={np.median(sp_times):.0f}ms")
    print(f"M3R matching: mean={np.mean(m_times):.0f}ms, median={np.median(m_times):.0f}ms")
    print(f"Speedup needed: {np.mean(m_times)/np.mean(sp_times):.1f}x slower")
