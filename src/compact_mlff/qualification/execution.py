"""Bind existing nested GPU leases to one verified physical device."""
import os
from compact_mlff import resources
from compact_mlff.resources import gpu_inventory as gpu_inventory


def configure_device(index, inventory=None):
    """Call before creating any CUDA context, in every P7 Python worker.

    GPU0 retains the legacy lock, GPU1 retains the P6 GPU1 lock. Independent
    open descriptions serialize contenders; nested adapters borrow their
    parent's inherited descriptor through the existing resources contract.
    """
    if type(index) is not int or index not in (0, 1):
        raise ValueError('P7 supports the two verified workstation devices only')
    rows = gpu_inventory() if inventory is None else inventory
    matches = [row for row in rows if row['index'] == index]
    if len(matches) != 1:
        raise ValueError('Physical GPU index is unavailable or ambiguous')
    device = matches[0]
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None and visible not in (str(index), device['uuid']):
        raise ValueError('CUDA visibility does not match the physical GPU lease')
    target = resources.gpu_lease_path(index)
    if resources._GPU_FD is not None and resources._ACTIVE_GPU_LEASE != (device['uuid'], target):
        raise ValueError('Cannot change device while a GPU lease is held')
    os.environ['CUDA_VISIBLE_DEVICES'] = device['uuid']
    resources._GPU_LOCK = target
    resources._GPU_ASSIGNMENT = (device['uuid'], target)
    return {**device, 'logical_device': 'cuda:0', 'lease': str(target)}
