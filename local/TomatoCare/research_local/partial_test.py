"""Offline acceptance fixture only. Skip the B06 load without touching the cache."""
from .server import engine
load=engine.load
engine.load=lambda:load(omit="B06")
from . import offline
