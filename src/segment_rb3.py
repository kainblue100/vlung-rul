"""
自 CT 气道树定位右上叶前段 (RB3 / B3) 并划定其供应territory。

命名: Boyden 分段命名法, 右上叶含 B1 尖段、B2 后段、B3 前段。
方位判定不靠假设 CT 的方向矩阵, 而是用 TotalSegmentator 的
椎体(后方)与胸骨(前方)质心实测确定"前"方向, 避免左右/前后弄反。
"""
import numpy as np
from scipy import ndimage as ndi


def anterior_axis(vert_centroid_mm, stern_centroid_mm):
    """由胸骨指向椎体为"后", 取反为"前"。返回单位向量 (z,y,x 顺序, mm)。"""
    v = np.asarray(vert_centroid_mm, float) - np.asarray(stern_centroid_mm, float)
    n = np.linalg.norm(v)
    if n < 1e-9:
        raise ValueError("椎体与胸骨质心重合, 无法定方位")
    return -v / n          # 前方向


def superior_axis(lung_mask, spacing_zyx):
    """由肺掩膜的 z 范围确定"上"方向 (指向肺尖)。
    肺尖比肺底窄, 用逐层面积判定, 不假设 z 递增即向上。"""
    a = np.asarray(lung_mask) > 0
    area = a.sum(axis=(1, 2)).astype(float)
    nz = np.nonzero(area)[0]
    if len(nz) < 3:
        raise ValueError("肺掩膜太薄")
    lo, hi = nz[0], nz[-1]
    third = max((hi - lo) // 3, 1)
    # 面积小的一端是肺尖
    top_is_high = area[hi-third:hi+1].mean() < area[lo:lo+third].mean()
    return (np.array([1.0, 0, 0]) if top_is_high else np.array([-1.0, 0, 0]))


def skeleton_to_branches(graph, radius_mm, min_branch_vox=3):
    """把骨架点图切成分支段 (在度数!=2 的节点处切断)。"""
    pts, edges, deg = graph['points_vox'], graph['edges'], graph['degree']
    adj = {i: [] for i in range(len(pts))}
    for i, j in edges:
        adj[i].append(j); adj[j].append(i)
    nodes = set(i for i in adj if deg[i] != 2)
    visited_edge = set()
    branches = []
    for s in nodes:
        for nb in adj[s]:
            if (s, nb) in visited_edge:
                continue
            path = [s, nb]
            visited_edge.add((s, nb)); visited_edge.add((nb, s))
            cur, prev = nb, s
            while deg[cur] == 2:
                nxt = [k for k in adj[cur] if k != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                visited_edge.add((prev, cur)); visited_edge.add((cur, prev))
                path.append(cur)
            if len(path) >= min_branch_vox:
                branches.append(path)
    return branches


def assign_territory(lobe_mask, subtree_points_vox, spacing_zyx, labels):
    """
    把肺叶体素按"最近气道子树"分配给各段。
    subtree_points_vox: list of (N_i,3) 每段子树的骨架点
    返回 territory 标签体 (0=未分配, 1..k 对应 labels)
    """
    from scipy.spatial import cKDTree
    sp = np.asarray(spacing_zyx, float)
    idx = np.array(np.nonzero(lobe_mask)).T
    if len(idx) == 0:
        return None
    best_d = np.full(len(idx), np.inf)
    best_l = np.zeros(len(idx), np.int16)
    for k, pts in enumerate(subtree_points_vox, start=1):
        if len(pts) == 0:
            continue
        t = cKDTree(np.asarray(pts, float) * sp)
        d, _ = t.query(idx * sp)
        upd = d < best_d
        best_d[upd] = d[upd]; best_l[upd] = k
    out = np.zeros(lobe_mask.shape, np.int16)
    out[idx[:, 0], idx[:, 1], idx[:, 2]] = best_l
    return out


def build_tree(graph, radius_vol, spacing_zyx, seed_vox, min_len_mm=2.0):
    """
    把骨架点图组装成有根的分支树。
    返回 segs: [{id,parent,children,path(点索引),p0,p1,len_mm,d_med,n_pts}]
    坐标为 (z,y,x) mm。
    """
    pts, edges, deg = graph['points_vox'], graph['edges'], graph['degree']
    sp = np.asarray(spacing_zyx, float)
    adj = {i: [] for i in range(len(pts))}
    for i, j in edges:
        adj[i].append(j); adj[j].append(i)

    # 26 邻接骨架中一个分叉是【一簇】高度数体素, 相邻簇体素之间会生成极短的段,
    # 被长度过滤后整棵树会断开 (本项目踩过: 最后只剩 1 段)。
    # 解法: 先把相邻的 deg!=2 体素收缩成同一个节点。
    junc_vox = set(i for i in range(len(pts)) if deg[i] != 2)
    cluster = {}
    cid = 0
    for v in junc_vox:
        if v in cluster:
            continue
        stack, comp = [v], []
        cluster[v] = cid
        while stack:
            u = stack.pop(); comp.append(u)
            for w in adj[u]:
                if w in junc_vox and w not in cluster:
                    cluster[w] = cid; stack.append(w)
        cid += 1
    n_clusters = cid

    raw, seen = [], set()
    for v in junc_vox:
        for nb in adj[v]:
            if nb in junc_vox and cluster[nb] == cluster[v]:
                continue                      # 簇内部, 不成段
            if (v, nb) in seen:
                continue
            path = [v, nb]; seen.add((v, nb)); seen.add((nb, v))
            cur, prev = nb, v
            while cur not in junc_vox:
                nx = [k for k in adj[cur] if k != prev]
                if not nx:
                    break
                prev, cur = cur, nx[0]
                seen.add((prev, cur)); seen.add((cur, prev))
                path.append(cur)
            raw.append(path)
    # 段按"簇端点对"去重: 同一对簇之间的平行短段只留最长的
    def ckey(p):
        a = cluster.get(p[0], ('v', p[0])); b = cluster.get(p[-1], ('v', p[-1]))
        return (min(a, b, key=str), max(a, b, key=str))

    def L(path):
        P = pts[path] * sp
        return float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))

    best = {}
    for p in raw:
        k = ckey(p)
        if k not in best or L(p) > L(best[k]):
            best[k] = p
    raw = [p for p in best.values() if L(p) >= min_len_mm]

    # 端点用【簇 id】索引, 而不是体素 id
    def node_of(v):
        return cluster[v] if v in cluster else ('v', v)
    ends = {}
    for k, p in enumerate(raw):
        ends.setdefault(node_of(p[0]), []).append((k, 0))
        ends.setdefault(node_of(p[-1]), []).append((k, 1))

    # 找根: 含种子点或离种子最近的段
    sp_seed = np.asarray(seed_vox, float) * sp
    def dist_to_seed(p):
        P = pts[p] * sp
        return float(np.min(np.linalg.norm(P - sp_seed, axis=1)))
    root = int(np.argmin([dist_to_seed(p) for p in raw]))

    segs = [dict(id=k, parent=-1, children=[], path=list(p)) for k, p in enumerate(raw)]
    # BFS 定向
    from collections import deque
    # 根段方向: 让靠近种子的一端作为 p0
    P = pts[raw[root]] * sp
    if np.linalg.norm(P[0] - sp_seed) > np.linalg.norm(P[-1] - sp_seed):
        segs[root]['path'].reverse()
    visited = {root}
    q = deque([root])
    while q:
        k = q.popleft()
        tail = node_of(segs[k]['path'][-1])
        for (m, side) in ends.get(tail, []):
            if m in visited:
                continue
            if side == 1:
                segs[m]['path'].reverse()
            segs[m]['parent'] = k
            segs[k]['children'].append(m)
            visited.add(m); q.append(m)
    segs = [s for s in segs if s['id'] in visited]
    idmap = {s['id']: i for i, s in enumerate(segs)}
    for s in segs:
        s['id'] = idmap[s['id']]
        s['parent'] = idmap.get(s['parent'], -1)
        s['children'] = [idmap[c] for c in s['children'] if c in idmap]
    for s in segs:
        P = pts[s['path']] * sp
        r = np.array([radius_vol[tuple(pts[i])] for i in s['path']])
        s['p0'] = P[0]; s['p1'] = P[-1]
        s['len_mm'] = L(s['path'])
        s['d_med'] = float(2 * np.median(r))
        s['n_pts'] = len(s['path'])
    return segs, idmap.get(root, 0)


def subtree_points(segs, k, pts, spacing_zyx):
    """返回以 k 为根的子树全部骨架点 (mm)。"""
    sp = np.asarray(spacing_zyx, float)
    out, stack = [], [k]
    while stack:
        i = stack.pop()
        out.append(pts[segs[i]['path']] * sp)
        stack.extend(segs[i]['children'])
    return np.vstack(out) if out else np.zeros((0, 3))
