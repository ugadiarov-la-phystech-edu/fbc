"""Shared helpers for the fbc parity test suite.

The same tests run under two interpreters:

* the mujoco-py 2.1 reference, which records and validates the golden data, and
* the MuJoCo 4.1 port, which is compared against those goldens.

Import :mod:`fbc_testlib.bootstrap` before anything that imports
``fbc`` so the package under test is the one selected by
``FBC_PACKAGE_ROOT``.
"""
