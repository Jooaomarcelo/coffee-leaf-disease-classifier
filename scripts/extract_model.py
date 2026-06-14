import sys
import types
import pickle
import os
import joblib

# Mock Orange modules to allow unpickling without Orange installed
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

def main():
    pkcls_path = r"c:\Users\JoaoM\Documentos\Faculdade\7º Semestre\Visão Computacional\Projeto\models\resnet50-logistic-regression.pkcls"
    output_dir = r"c:\Users\JoaoM\Documentos\Faculdade\7º Semestre\Visão Computacional\Projeto\coffee-leaf-disease-classifier\models"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "resnet50-logistic-regression.joblib")

    print(f"Loading Orange model from: {pkcls_path}")
    if not os.path.exists(pkcls_path):
        print(f"Error: Model file not found at {pkcls_path}")
        return

    with open(pkcls_path, "rb") as f:
        model = pickle.load(f)

    print("Model unpickled successfully!")
    
    # Extract sklearn model
    skl_model = getattr(model, "skl_model", None)
    if skl_model is None:
        print("Error: Could not find 'skl_model' attribute inside the unpickled object.")
        return
        
    print(f"Underlying sklearn model: {type(skl_model)}")
    print(f"Classes (internal representation): {getattr(skl_model, 'classes_', None)}")
    print(f"Number of features: {getattr(skl_model, 'n_features_in_', None)}")
    
    # Try to find class names from Orange metadata
    class_names = None
    domain = getattr(model, "domain", None)
    if domain is not None:
        class_var = getattr(domain, "class_var", None)
        if class_var is not None:
            values = getattr(class_var, "values", None)
            if values:
                class_names = list(values)
            elif hasattr(class_var, "_value_index"):
                val_idx = class_var._value_index
                class_names = [k for k, v in sorted(val_idx.items(), key=lambda item: item[1])]
                
    if class_names:
        print(f"Found class names: {class_names}")
    else:
        print("Warning: Could not extract class names. Using default mapping.")
        class_names = ["1_health", "2_miner", "3_rust", "4_phoma", "5_cercospora"]
            
    # Save clean model dict
    save_data = {
        "model": skl_model,
        "class_names": class_names
    }
    
    joblib.dump(save_data, output_path)
    print(f"Successfully saved clean model to: {output_path}")

if __name__ == "__main__":
    main()
