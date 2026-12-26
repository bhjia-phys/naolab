"""Irreducible real-space exchange blocks on a periodic AO mesh."""
import numpy as np

from symbasis.bonds import bond_orbits, periodic_rotation


class ExchangeStars:
    """One native output per orbit. Only send that block to ranks using it."""
    def __init__(self, sym, period, comm, nspin):
        self.period = np.asarray(period)
        self.comm = comm
        self.nspin = nspin
        nat = len(sym.ops[0].perm)
        # Same contiguous partition as the geometry and the native output.
        partitions = np.array_split(np.arange(nat), comm.size)
        owner = np.repeat(np.arange(comm.size), [len(rows) for rows in partitions])
        self.send = [[] for _ in range(comm.size)]
        self.local = {}
        self.sectors = []
        self.count = nat*nat*int(np.prod(period))

        # No shifted-mesh sign is needed: the actual native period already
        # doubles the shifted axes. Retain automorphisms of that lattice.
        actions = {}
        for op in sym.ops:
            if periodic_rotation(op.w, self.period) is not None:
                actions.setdefault((op.w.tobytes(), op.t.tobytes()), op)
        actions = tuple(actions.values())
        for key, images in bond_orbits(actions, self.period):
            self.sectors.append(key)
            ranks = {owner[a] for a, _, _ in images}
            if owner[key[0]] == comm.rank:
                for rank in ranks:
                    self.send[rank].append(key)
            if comm.rank in ranks:
                self.local[key] = [(target, None if target == key else actions[moves[0].operation])
                                   for target, moves in images.items() if owner[target[0]] == comm.rank]

    def restore(self, channels):
        """Return local K(0,R), jointly rotating the Pauli or collinear channels."""
        values = {}
        for s, channel in enumerate(channels):
            for (i, j, r), block in channel.items():
                key = i, j, tuple(np.remainder(r, self.period))
                if key not in values:
                    values[key] = np.zeros((self.nspin, *block.shape), dtype=complex)
                values[key][s] = block
        if self.comm.size > 1:
            batches = self.comm.alltoall([{k: values[k] for k in keys if k in values} for keys in self.send])
            values = {k: v for batch in batches for k, v in batch.items()}
        result = [{} for _ in range(self.nspin)]
        for key, value in values.items():
            i, j, _ = key
            for target, op in self.local[key]:
                block = value
                if op is not None:
                    block = op.rotations[i] @ (value.conj() if op.anti else value) @ op.rotations[j].T
                    if self.nspin > 1:
                        block = (op.field_map(self.nspin) @ block.reshape(self.nspin, -1)).reshape(block.shape)
                for channel, part in zip(result, block):
                    channel[target] = part
        return result
