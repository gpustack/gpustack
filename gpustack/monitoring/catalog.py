"""Page metric definitions over normalized engine and Worker exporter families."""

from dataclasses import dataclass
from typing import List, Optional

from . import config as query_config


@dataclass(frozen=True)
class MetricDefinition:
    key: str
    family: str
    kind: str
    unit: str
    measurement_scope: str
    denominator: Optional[str] = None
    scale: float = 1.0
    per_source: bool = False
    query_profile: str = 'gauge'
    section: str = 'llm'


def model_metric_definitions(backend: str) -> List[MetricDefinition]:
    return [
        MetricDefinition(
            key=key,
            **metric.for_backend(backend).model_dump(exclude={'backend_overrides'}),
        )
        for key, metric in query_config.get_query_config().metrics.items()
    ]


_HARDWARE = query_config.get_query_config().hardware_metrics
HARDWARE_DEFINITIONS = {
    key: (metric.family, metric.unit, metric.minimum, metric.maximum)
    for key, metric in _HARDWARE.items()
}
HARDWARE_KEYS = tuple(key for key, metric in _HARDWARE.items() if metric.model_resource)
HARDWARE_QUERY_PROFILES = {
    key: metric.query_profile for key, metric in _HARDWARE.items()
}
HARDWARE_KINDS = {key: metric.kind for key, metric in _HARDWARE.items()}
RDMA_HARDWARE_KEYS = tuple(key for key in _HARDWARE if key.startswith('rdma_'))
RDMA_COUNTER_SUPPORT_KEY = {
    'rdma_link_down': 'link_down',
    'rdma_pcs_symbol_errors': 'pcs_symbol_errors',
    'rdma_fec_corrected_bits': 'fec_corrected_bits',
    'rdma_fec_corrected_blocks': 'fec_corrected_blocks',
    'rdma_fec_uncorrectable_blocks': 'fec_uncorrectable_blocks',
    'rdma_port_rcv_errors': 'port_rcv_errors',
    'rdma_port_xmit_discards': 'port_xmit_discards',
    'rdma_excessive_buffer_overrun_errors': 'excessive_buffer_overrun_errors',
    'rdma_np_cnp_sent': 'np_cnp_sent',
    'rdma_rp_cnp_handled': 'rp_cnp_handled',
    'rdma_out_of_buffer': 'out_of_buffer',
    'rdma_rx_bytes': 'rx_bytes',
    'rdma_tx_bytes': 'tx_bytes',
}
