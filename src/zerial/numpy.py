from __future__ import absolute_import

from operator import attrgetter, methodcaller
import sys

import attr
import numpy as np  # fail early if not installed

from ._core import DEFAULT_PASSTHRUS, Ztructurer


# Shamelessly stolen from https://github.com/lebedov/msgpack-numpy

if sys.version_info >= (3, 0):
    # Your serialization layer is going to have to support binary data
    numpy_required_passthrus = DEFAULT_PASSTHRUS + (bytes,)

    if sys.platform == 'darwin':
        # TODO: Can we really not rely on the data on darwin?
        ndarray_to_bytes = methodcaller('tobytes')
    else:
        # TODO: we can probably get away with saving f_contiguous
        # if we reconstruct correctly on the other side
        ndarray_to_bytes = lambda x: (
            x.data if x.flags.c_contiguous else x.tobytes()
        )

    num_to_bytes = attrgetter('data')

    # TODO: do we need this
    def tostr(x):
        if isinstance(x, bytes):
            return x.decode()
        else:
            return str(x)
else:
    numpy_required_passthrus = DEFAULT_PASSTHRUS

    if sys.platform == 'darwin':
        ndarray_to_bytes = methodcaller('tobytes')
    else:
        ndarray_to_bytes = lambda x: (
            memoryview(x.data) if x.flags.c_contiguous else x.tobytes()
        )

    num_to_bytes = lambda obj: memoryview(obj.data)

    tostr = lambda x: x


def buffer_to_ndarray(v, *xs, **kw):
    v = v.tobytes() if isinstance(v, memoryview) else v
    # We have to copy to get an "owned", writable array
    # TODO: find a better way around this that isn't as expensive
    return np.frombuffer(v, *xs, **kw).copy()


@attr.s
class NdarrayEncoder(object):

    def encode(self, inst, ztr):
        """TODO: Implement this function"""
        return {
            'data': ndarray_to_bytes(inst),
            'dtype': inst.dtype.str,
            'shape': inst.shape
        }

    def decode(self, data, ztr):
        """TODO: Implement this function"""
        return buffer_to_ndarray(
            self.tobytes(data['data'], data['dtype'], data['shape']),
            dtype=data['dtype']
        ).reshape(data['shape'])

    def tobytes(self, data, descr, shape):
        """TODO: Implement this function"""
        if isinstance(data, memoryview):
            return data.tobytes()
        return data


the_numpy_structurer = Ztructurer(
    permitted_passthrus=numpy_required_passthrus,
    encoders={np.ndarray: NdarrayEncoder()}
)
