from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier


def lr_factory():
    return LogisticRegression(max_iter=1000, solver='liblinear')


def dt_factory():
    return DecisionTreeClassifier(max_depth=8, min_samples_leaf=10, random_state=0)


def knn_factory():
    return KNeighborsClassifier(n_neighbors=15, n_jobs=-1)


_FACTORIES = {
    'LR' : lr_factory,
    'DT' : dt_factory,
    'KNN': knn_factory,
}


def get_factory(name):
    if name not in _FACTORIES:
        raise ValueError(f'Unknown classifier: {name}. Available: {list(_FACTORIES)}')
    return _FACTORIES[name]
