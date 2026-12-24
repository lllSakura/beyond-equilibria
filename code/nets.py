import json, os
import numpy as np
import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def _lcc(G):
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return nx.convert_node_labels_to_integers(G)


def _sf(N, expo, kmin, seed):
    rng = np.random.default_rng(seed)
    while True:
        k = np.floor(kmin * (1 - rng.random(N)) ** (-1 / (expo - 1))).astype(int)
        k = np.minimum(k, int(np.sqrt(N * kmin)))
        if k.sum() % 2 == 0:
            break
    G = nx.Graph(nx.configuration_model(k.tolist(), seed=int(seed)))
    G.remove_edges_from(nx.selfloop_edges(G))
    return _lcc(G)


def random_bipartite(nP, nA, conn, seed):
    rng = np.random.default_rng(seed)
    while True:
        B = (rng.random((nP, nA)) < conn).astype(float)
        if B.sum(0).min() > 0 and B.sum(1).min() > 0:
            break
    return B


def bip_to_Y(B):
    B = np.asarray(B, float)
    nP, nA = B.shape
    N = nP + nA
    Y = np.zeros((N, N))
    Y[:nP, nP:] = B
    Y[nP:, :nP] = B.T
    return Y


def _bip_lcc(B):
    B = np.asarray(B, float)
    B = B[B.sum(1) > 0][:, B.sum(0) > 0]
    G = nx.from_numpy_array(bip_to_Y(B))
    comp = max(nx.connected_components(G), key=len)
    nP = B.shape[0]
    rows = sorted(i for i in comp if i < nP)
    cols = sorted(i - nP for i in comp if i >= nP)
    return B[np.ix_(rows, cols)]


def synthetic():
    out = {}
    out["ER_k6"] = _lcc(nx.gnm_random_graph(200, 600, seed=11))
    out["ER_k12"] = _lcc(nx.gnm_random_graph(200, 1200, seed=12))
    out["ER_k24"] = _lcc(nx.gnm_random_graph(200, 2400, seed=13))
    out["ER_k60"] = _lcc(nx.gnm_random_graph(200, 6000, seed=14))
    out["SF_g2.5"] = _sf(300, 2.5, 3, 15)
    out["WS_k6"] = _lcc(nx.watts_strogatz_graph(200, 6, 0.1, seed=16))
    out["REG_k6"] = _lcc(nx.random_regular_graph(6, 200, seed=17))
    res = {k: dict(Y=nx.to_numpy_array(G), cls="synthetic", nP=None) for k, G in out.items()}
    B = random_bipartite(60, 90, 0.12, 18)
    res["BIP_60x90"] = dict(Y=bip_to_Y(B), cls="synthetic", nP=60)
    return res


def empirical_unipartite():
    d = json.load(open(os.path.join(DATA, "unipartite_networks.json")))
    res = {}
    for k, E in d.items():
        G = _lcc(nx.Graph([tuple(e) for e in E]))
        res[k.split("/")[0]] = dict(Y=nx.to_numpy_array(G, nodelist=range(G.number_of_nodes())),
                                    cls="empirical", nP=None)
    return res


def webs():
    d = json.load(open(os.path.join(DATA, "bipartite_webs.json")))
    res = {}
    for k, B in d.items():
        B = _bip_lcc(B)
        res[k] = dict(Y=bip_to_Y(B), cls="web", nP=B.shape[0])
    return res


def all_networks():
    r = {}
    r.update(synthetic())
    r.update(empirical_unipartite())
    r.update(webs())
    return r


def p_spectrum(Y):
    k = Y.sum(1)
    S = Y / np.sqrt(np.outer(k, k))
    return np.linalg.eigvalsh(S)
