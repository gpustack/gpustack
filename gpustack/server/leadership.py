"""The term in which this server decides for the cluster.

Every change of leader starts a new term with a higher number, the epoch. An
order that only the leader may give carries the epoch it was given in, so that
one from an earlier leader is told from the present one's.
"""

from typing import Optional

from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.server.coordinator.base import Coordinator

_coordinator: Optional[Coordinator] = None


def set_coordinator(coordinator: Optional[Coordinator]) -> None:
    global _coordinator
    _coordinator = coordinator


async def leader_epoch(session: AsyncSession, for_write: bool = True) -> Optional[int]:
    """The epoch this server leads in, None if it does not lead.

    Asked in the transaction of the write it is for, after the rows that change
    are locked.

    Args:
        for_write: False if nothing is written that depends on the answer, so that
            the lease need not be kept from changing.
    """
    if _coordinator is None:
        return 0
    return await _coordinator.leader_epoch(session, for_write)
