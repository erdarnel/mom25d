"""Reference from a part of a Solver back to it that does not keep it alive (decision 63).

Solver -> operator -> Solver is a cycle: a finished model stayed in memory until Python's garbage collection happened to run,
so a script solving one large model after the other held two or more of them.
"""

import weakref


class BackRef:
    """Class attribute: `solver = BackRef()`; assign and read self.solver as usual."""

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, obj, owner=None):
        if obj is None:
            return self
        try:
            out = obj.__dict__[self.name]()
        except KeyError:
            raise AttributeError(self.name) from None
        if out is None:
            raise ReferenceError(f"the {self.name} of this {type(obj).__name__} is gone: keep a reference to it while using its parts")
        return out

    def __set__(self, obj, value):
        obj.__dict__[self.name] = weakref.ref(value)
