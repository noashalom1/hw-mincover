import pytest
import itertools, time
import networkx as nx
from mincover import mincover
from testcases import parse_testcases

testcases = parse_testcases("testcases.txt")

def run_testcase(input:str):
    graph = nx.Graph(input)
    cover = mincover(graph)
    return len(cover)

@pytest.mark.parametrize("testcase", testcases, ids=[testcase["name"] for testcase in testcases])
def test_cases(testcase):
    actual_output = run_testcase(testcase["input"])
    assert actual_output == testcase["output"], f"Expected {testcase['output']}, got {actual_output}"


###### Helper functions for the new tests ######

def is_cover(graph: nx.Graph, cover: set) -> bool:
    """Check that every edge has at least one endpoint in the cover."""
    return all(u in cover or v in cover for (u, v) in graph.edges)

def mincover_by_brute_force(graph: nx.Graph) -> int:
    """The size of a smallest vertex cover, by checking all subsets. For small graphs only!"""
    nodes = list(graph.nodes)
    for size in range(len(nodes) + 1):
        for subset in itertools.combinations(nodes, size):
            if is_cover(graph, set(subset)):
                return size
    return len(nodes)


###### The new tests ######

def test_empty_graphs():
    assert mincover(nx.Graph()) == set()                  # no nodes at all
    assert mincover(nx.Graph([])) == set()
    graph = nx.Graph(); graph.add_nodes_from([1, 2, 3])   # nodes but no edges
    assert mincover(graph) == set()

def test_single_edge():
    assert len(mincover(nx.Graph([(1, 2)]))) == 1

def test_star():
    # In a star, the center alone covers all the edges
    # (from k=2, since with a single edge both endpoints are optimal):
    for k in range(2, 10):
        assert mincover(nx.star_graph(k)) == {0}

def test_path():
    # A path with n nodes requires floor(n/2) vertices:
    for n in range(2, 12):
        assert len(mincover(nx.path_graph(n))) == n // 2

def test_cycle():
    # A cycle with n nodes requires ceil(n/2) vertices:
    for n in range(3, 12):
        assert len(mincover(nx.cycle_graph(n))) == (n + 1) // 2

def test_complete_graph():
    # A clique with n nodes requires n-1 vertices:
    for n in range(1, 10):
        assert len(mincover(nx.complete_graph(n))) == n - 1

def test_complete_bipartite():
    # By Koenig's theorem, a smallest cover of K_{m,n} has min(m,n) vertices:
    for m in range(1, 6):
        for n in range(1, 6):
            assert len(mincover(nx.complete_bipartite_graph(m, n))) == min(m, n)

def test_koenig_theorem_on_bipartite_graphs():
    # In a bipartite graph: minimum vertex cover == maximum matching.
    for k in range(5, 40, 5):
        graph = nx.bipartite.gnmk_random_graph(n=8, m=7, k=k, seed=k)
        assert len(mincover(graph)) == len(nx.max_weight_matching(graph))

def test_disconnected_components():
    # Two triangles + an isolated node:  2 + 2 + 0
    graph = nx.Graph([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
    graph.add_node(6)
    assert len(mincover(graph)) == 4

def test_self_loop():
    # A self-loop can be covered only by its own node:
    graph = nx.Graph([(0, 0), (1, 2)])
    cover = mincover(graph)
    assert 0 in cover and len(cover) == 2

def test_non_integer_node_names():
    graph = nx.Graph([("a", "b"), ("b", "c"), ("c", "a")])
    cover = mincover(graph)
    assert len(cover) == 2 and is_cover(graph, cover)

def test_result_is_a_valid_cover():
    # The returned object must be a set of nodes that really covers all the edges:
    for seed in range(20):
        graph = nx.gnp_random_graph(15, 0.3, seed=seed)
        cover = mincover(graph)
        assert isinstance(cover, set)
        assert cover.issubset(set(graph.nodes))
        assert is_cover(graph, cover), f"seed {seed}: {cover} is not a cover"

def test_small_random_graphs_against_brute_force():
    for seed in range(30):
        graph = nx.gnp_random_graph(9, 0.4, seed=seed)
        assert len(mincover(graph)) == mincover_by_brute_force(graph), f"failed on seed {seed}"

def test_large_random_graphs():
    # The function must be correct and fast on graphs with 50 nodes and up to 1000 edges:
    for probability in (0.2, 0.5, 0.8):
        graph = nx.gnp_random_graph(50, probability, seed=int(probability * 10))
        start = time.perf_counter()
        cover = mincover(graph)
        duration = time.perf_counter() - start
        assert is_cover(graph, cover)
        assert duration < 1, f"took {duration:.2f} seconds on p={probability}"

def test_large_graphs_with_known_answer():
    # 25 disjoint edges: exactly one endpoint of each edge is needed.
    graph = nx.Graph([(2 * i, 2 * i + 1) for i in range(25)])
    assert len(mincover(graph)) == 25

    # A complete graph on 50 nodes (1225 edges) requires 49 vertices:
    start = time.perf_counter()
    assert len(mincover(nx.complete_graph(50))) == 49
    assert time.perf_counter() - start < 1
