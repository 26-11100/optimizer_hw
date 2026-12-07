# -*- coding: utf-8 -*-
"""全部智能体的统一接口。ctx 是全链路共享的字典，各 agent 只读写自己的键。"""
from abc import ABC, abstractmethod


class Ctx(dict):
    """带默认值的上下文，避免 KeyError"""
    def __missing__(self, k):
        return None


class Agent(ABC):
    name = "agent"

    def __init__(self, **kw):
        self.cfg = kw
        self.fitted = False

    @abstractmethod
    def __call__(self, inp, ctx):
        """返回本 agent 的输出 dict，调用方负责 merge 进 ctx"""
        raise NotImplementedError

    def fit(self, data, ctx=None):
        """需要校准的 agent 覆写此方法"""
        self.fitted = True
        return self

    def log(self):
        return {"name": self.name, "fitted": self.fitted, "cfg": self.cfg}
