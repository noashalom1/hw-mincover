# import subprocess, sys
# subprocess.check_call([sys.executable, "-m", "pip", "install", "cvxpy"], stdout=subprocess.DEVNULL)
# subprocess.check_call([sys.executable, "-m", "pip", "install", "networkx>=3.4"], stdout=subprocess.DEVNULL)

import networkx as nx, cvxpy, numpy as np
np.float_ = np.float64

def mincover(graph: nx.Graph)->set:
    """
    Return a minimum-cardinality vertex cover in the given graph.

    >>> len(mincover(nx.Graph([(1,2),(2,3)])))
    1
    >>> len(mincover(nx.Graph([(1,2),(2,3),(3,1)])))
    2
    >>> len(mincover(nx.Graph([(1,2),(2,3),(3,4),(4,1)])))
    2
    >>> len(mincover(nx.Graph([])))
    0
    """
    nodes = list(graph.nodes)
    if len(nodes) == 0:
        return set()

    # A binary variable per node: x[i]==1 iff node i belongs to the cover.
    index = {node: i for i, node in enumerate(nodes)}
    x = cvxpy.Variable(len(nodes), integer=True)

    # Objective: minimize the size of the cover.
    objective = cvxpy.Minimize(cvxpy.sum(x))

    # Note: constraints can only use ==, >=, <=.  The other operators are not allowed.
    constraints = [x >= 0, x <= 1]
    for (u, v) in graph.edges:
        if u == v:                                  # a self-loop is covered only by its own node
            constraints.append(x[index[u]] >= 1)
        else:                                       # every edge is covered by at least one endpoint
            constraints.append(x[index[u]] + x[index[v]] >= 1)

    prob = cvxpy.Problem(objective, constraints)
    prob.solve()
    if prob.status != "optimal":
        raise ValueError("mincover status is " + str(prob.status))

    return {node for node in nodes if np.round(x.value[index[node]]) == 1}

if __name__ == '__main__':
    import doctest
    print(doctest.testmod())

    # Use this code for testing via console input-output:
    # edges=eval(input())
    # graph = nx.Graph(edges)
    # print(len(mincover(graph)))
