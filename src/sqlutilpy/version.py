import importlib.metadata

try:
    # the version comes from the git tag at build time
    __version__ = importlib.metadata.version('sqlutilpy')
except importlib.metadata.PackageNotFoundError:
    # the source tree is used without being installed
    __version__ = 'unknown'
