from see.model.base import Model


def make_model(name: str) -> Model:
    if name == 'DoubleIntegrator':
        from see.model.double_integrator import DoubleIntegratorModel
        model = DoubleIntegratorModel()
    elif name == 'Pendulum':
        from see.model.pendulum import PendulumModel
        model = PendulumModel()
    elif name == 'Unicycle':
        from see.model.unicycle import UnicycleModel
        model = UnicycleModel()
    else:
        raise ValueError(f'Model {name} not found!')
    return model
