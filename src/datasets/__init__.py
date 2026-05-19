from .bank_marketing import load_bank_marketing
from .compas import load_compas

LOADERS = {
    'bank_marketing': load_bank_marketing,
    'compas'        : load_compas,
}

PRETTY_NAMES = {
    'bank_marketing': 'Bank Marketing',
    'compas'        : 'COMPAS',
}


def get_loader(name):
    name = name.lower()
    if name not in LOADERS:
        raise ValueError(f'Unknown dataset: {name}. Available: {list(LOADERS)}')
    return LOADERS[name]


def pretty_name(name):
    return PRETTY_NAMES.get(name.lower(), name)


__all__ = ['load_bank_marketing', 'load_compas', 'get_loader', 'pretty_name', 'LOADERS', 'PRETTY_NAMES']
