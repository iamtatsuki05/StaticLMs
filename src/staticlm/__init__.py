from importlib.metadata import version

from transformers import AutoConfig, AutoModel

from staticlm.model import (
    Backbone,
    Conditioning,
    ReScanConfig,
    ReScanDecoder,
    ReScanOutput,
    TableSource,
    load_static_table,
)

__version__ = version('staticlm')

AutoConfig.register(ReScanConfig.model_type, ReScanConfig)
AutoModel.register(ReScanConfig, ReScanDecoder)

__all__ = [
    'Backbone',
    'Conditioning',
    'ReScanConfig',
    'ReScanDecoder',
    'ReScanOutput',
    'TableSource',
    '__version__',
    'load_static_table',
]
