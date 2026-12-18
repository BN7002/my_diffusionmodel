from abc import ABC
import torch
from abstract import ODE, SDE, ConditionalProbabilityPath, Param, Sampleable, Simulator


class Alpha(Param, ABC):
    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        return t

    def dt(self, t: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(t)


class Beta(Param, ABC):
    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((1 - t).clamp(min=0.0))

    def dt(self, t: torch.Tensor) -> torch.Tensor:
        return -0.5 / torch.sqrt((1 - t).clamp(min=1e-5))


class GaussianConditionalProbabilityPath(ConditionalProbabilityPath):
    def __init__(self, p_data: Sampleable, alpha: Alpha, beta: Beta):
        super().__init__()
        self.p_data = p_data
        self.alpha: Alpha = alpha
        self.beta: Beta = beta

    def sample_conditioning_variable(self, n_samples: int) -> torch.Tensor:
        return self.p_data.sample(n_samples)

    def sample_conditional_path(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
            Interpolation between sample z ~ p_data , and pure noise with scheduler of alpha and beta.
        """
        return self.alpha(t) * z + self.beta(t) * torch.randn_like(z)

    def conditional_vector_field(self, x: torch.Tensor, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        r"""
        Flow Matching (predict velocity)

        We want to know how X_t is changing with respect to t (the velocity from x toward z at time t):
            $$\frac{dX_t}{dt} = \dot{\alpha}_t z + \dot{\beta}_t \epsilon$$

        Since we are only given (x, z, t) and don't have eps, we recover it from the interpolation:
            $$x = \alpha_t z + \beta_t \epsilon \implies \epsilon = \frac{x - \alpha_t z}{\beta_t}$$

        Substituting eps back into the velocity gives:
            $$u_t(x \mid z) = \dot{\alpha}_t z + \dot{\beta}_t \frac{x - \alpha_t z}{\beta_t}
                            = \left(\dot{\alpha}_t - \frac{\dot{\beta}_t}{\beta_t}\alpha_t\right) z + \frac{\dot{\beta}_t}{\beta_t} x$$
        """


        alpha_t = self.alpha(t)
        beta_t = self.beta(t).clamp(min=1e-5)
        d_alpha_t = self.alpha.dt(t)
        d_beta_t = self.beta.dt(t)

        # We can rewrite is as      d_alpha_t*z      +            (d_beta_t / beta_t)*(x - alpha_t * z).
        # Where                     ^^^^^^^^^^^                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        #                           velocity of going               velocity of moving away from initial noise.  
        #                           to the z
        #                                     
        # return (move torward z) + (kill off the remaining noise)
        return (d_alpha_t - (d_beta_t / beta_t) * alpha_t) * z + (d_beta_t / beta_t) * x

    def conditional_score(self, x: torch.Tensor, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Score Matching / Diffusion (predict score)
        https://gist.github.com/BN7002/92b6b328e5eaa2f06edcf952454f883d

        
        """
        beta_sq = (self.beta(t) ** 2).clamp(min=1e-5)
        return (self.alpha(t) * z - x) / beta_sq

# How it should look like
class ConditionalVectorField(torch.nn.Module):
    def __init__(self, path: ConditionalProbabilityPath, z: torch.Tensor, sigma: float):
        super().__init__()
        self.path = path
        self.sigma = sigma
        self.z = z

    def drift_coefficient(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        bs = x.shape[0]
        z = self.z.reshape(1, -1).expand(bs, -1)
        return (
            self.path.conditional_vector_field(x, z, t)
            + 0.5 * (self.sigma ** 2) * self.path.conditional_score(x, z, t)
        )

    def diffusion_coefficient(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.full_like(x, self.sigma)

class EulerSolver(Simulator):
    def __init__(self, ode: ODE):
        self.ode = ode
        pass
    def step(self, xt, t, h):
        return xt + h*self.ode.drift_coefficient(xt, t)
    
class EulerMaruyamaSolver(Simulator):
    def __init__(self, sde: SDE):
        self.sde = sde

    def step(self, xt: torch.Tensor, t: torch.Tensor, dt: float | torch.Tensor) -> torch.Tensor:
        # $$X_{t+h} = X_t + h \, f(X_t, t) + \sigma \sqrt{h} \, \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$
        return (
            xt
            + dt * self.sde.drift_coefficient(xt, t)
            + (dt ** 0.5) * self.sde.diffusion_coefficient(xt, t) * torch.randn_like(xt)
        )


class BrownianMotion(SDE):
    def __init__(self, sigma: float | torch.Tensor):
        self.sigma = sigma

    def drift_coefficient(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(xt)

    def diffusion_coefficient(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(xt) * self.sigma



def build_net(cfg: dict):

    dims = cfg["dims"]
    acts = cfg["activations"]
    layers = []
    for l_idx in range(len(dims)-1):
        layers.append(torch.nn.Linear(dims[l_idx], dims[l_idx+1]))
        if l_idx < len(dims) - 2:
            layers.append(acts[l_idx])
    return torch.nn.Sequential(*layers)


class MLPVectorField(torch.nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.net = build_net(cfg)
        pass
    def forward(self, x: torch.Tensor, t: torch.Tensor):
        if t.ndim == 1:
            t = t.unsqueeze(-1)
        if t.shape[0] == 1 and x.shape[0] > 1:
            t = t.expand(x.shape[0], -1)
        xt = torch.cat([x, t], dim=-1)
        return self.net(xt)


FLOW_MATCHING = 0
SCORE_MATCHING = 1
def train_loop(cfg: dict):
    device = cfg["device"]
    alpha = Alpha()
    beta = Beta()
    # our path consist of some p_data , so our dataset.
    path = GaussianConditionalProbabilityPath(p_data=cfg["dataset"], alpha=alpha, beta=beta)
    
    # parametrized VF ()
    model_cfg = {}
    model = MLPVectorField(cfg=model_cfg)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3))

    mode = FLOW_MATCHING

    for epoch in range(cfg["n_epochs"]):
        for step in range(cfg["n_steps"]):
            # get samples
            z = path.sample_conditioning_variable(cfg["batch_size"])
            # get random time [0,1)
            t = torch.rand(cfg["batch_size"], 1, device=device) * (1.0-1e-3)
            x = path.sample_conditional_path(z, t)
            # Flow Matching (predict velocity)
            if mode == FLOW_MATCHING:
                u_target = path.conditional_vector_field(x, z, t)
                # we are taking x that is an interpolation between noise and our sample z from p_data
                u_pred = model.forward(x, t)
                loss = torch.nn.functional.mse_loss(input=u_pred, target=u_target)
            if mode == SCORE_MATCHING: 
                # Score Matching / Diffusion (predict score)
                s_target = path.conditional_score(x, z, t)
                s_pred = model.forward(x, t)
                weight = path.beta(t)**2
                loss = (weight * (s_pred - s_target)**2).mean()
                # end Score matching


            optim.zero_grad()
            loss.backward()
            optim.step()
    return model

# Flow matching
class InferenceLearnedVectorFieldODE(ODE):
    def __init__(self, net):
        self.net = net
    @torch.no_grad()
    def drift_coefficient(self, xt, t):
        return self.net(xt, t)

# Flow matching
class InferenceLearnedVectorFieldSDE(SDE):
    def __init__(self, net: torch.nn.Module, alpha: Alpha, beta: Beta, sigma: float):
        self.net = net
        self.net.eval()
        self.alpha = alpha
        self.beta = beta
        self.sigma = sigma

    @torch.no_grad()
    def drift_coefficient(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        u_t = self.net(xt, t)

        # If sigma == 0, skip the score calculation (pure ODE)
        if self.sigma == 0.0:
            return u_t

        alpha_t = self.alpha(t)
        beta_t = self.beta(t)
        d_alpha_t = self.alpha.dt(t)
        d_beta_t = self.beta.dt(t)

        denom = (d_alpha_t * (beta_t ** 2) - alpha_t * d_beta_t * beta_t).clamp(min=1e-5)
        score = (alpha_t * u_t - d_alpha_t * xt) / denom

        return u_t + 0.5 * (self.sigma ** 2) * score

    def diffusion_coefficient(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.full_like(xt, self.sigma)
# Score matching
class InferenceLearnedScoreSDE(SDE):
    def __init__(self, net: torch.nn.Module, alpha: Alpha, beta: Beta, sigma: float):
        self.net = net
        self.net.eval()
        self.alpha = alpha
        self.beta = beta
        self.sigma = sigma

    @torch.no_grad()
    def drift_coefficient(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # https://gist.github.com/BN7002/92b6b328e5eaa2f06edcf952454f883d
        score = self.net(xt, t)
        
        alpha_t = self.alpha(t).clamp(min=1e-5)
        beta_t = self.beta(t).clamp(min=1e-5)
        d_alpha_t = self.alpha.dt(t)
        d_beta_t = self.beta.dt(t)

        #at = (beta_t**2 ) * ((d_alpha_t/alpha_t) - (d_beta_t/beta_t))
        #bt = (d_alpha_t / alpha_t) 
        
        #shrotened version
        bt = d_alpha_t / alpha_t
        at = (beta_t ** 2) * bt - d_beta_t * beta_t
        
        u_t = at*score + bt*xt


        return u_t + 0.5 * (self.sigma ** 2) * score

    def diffusion_coefficient(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.full_like(xt, self.sigma)



