import sys
import types
import pickle
import os

class MockModule(types.ModuleType):
    def __getattr__(self, name):
        class DummyClass:
            def __init__(self, *args, **kwargs):
                pass
            def __setstate__(self, state):
                self.__dict__.update(state)
            def __repr__(self):
                return f"<Mock {self.__class__.__name__}>"
        DummyClass.__name__ = name
        setattr(self, name, DummyClass)
        return DummyClass

class MockOrangeLoader:
    def __init__(self, fullname):
        self.fullname = fullname
    def create_module(self, spec):
        m = MockModule(self.fullname)
        m.__path__ = []
        return m
    def exec_module(self, module):
        pass

class MockOrangeFinder:
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith("Orange"):
            from importlib.machinery import ModuleSpec
            return ModuleSpec(fullname, MockOrangeLoader(fullname))
        return None

sys.meta_path.insert(0, MockOrangeFinder())

pkcls_path = r"c:\Users\JoaoM\Documentos\Faculdade\7º Semestre\Visão Computacional\Projeto\models\resnet50-logistic-regression.pkcls"

with open(pkcls_path, "rb") as f:
    model = pickle.load(f)

print("--- Inspecting Model Dict ---")
for k, v in model.__dict__.items():
    if k in ["domain", "original_domain"]:
        print(f"\n{k} dict:")
        for dk, dv in v.__dict__.items():
            print(f"  {dk}: {str(dv)[:150]}")
            if dk in ["class_vars", "class_var"]:
                # Let's inspect class vars
                if isinstance(dv, (list, tuple)):
                    for idx, item in enumerate(dv):
                        print(f"    Item {idx}: type={type(item)}, repr={item}")
                        if hasattr(item, "__dict__"):
                            print(f"      __dict__: {item.__dict__}")
                else:
                    if hasattr(dv, "__dict__"):
                        print(f"    Var __dict__: {dv.__dict__}")
