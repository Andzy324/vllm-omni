"""Install local measurement scopes in memory for the pinned runner only."""

import sys
import importlib.machinery as m


class Loader(m.SourceFileLoader):
    def get_code(self, fullname):
        src = self.get_source(fullname)
        a = "        # --- Model forward ---"
        b = "        if kstep_extra and kstep_frames == 0 and isinstance(hidden_states, torch.Tensor):"
        assert src.count(a) == src.count(b) == 1
        src = src.replace(
            a,
            a
            + """
        import p03_scope
        _p03 = None
        if not dummy_run and not is_profile:
            _p03 = p03_scope.start(input_batch, batch_desc, max_query_len, uniform_tok_count, runner_assisted_full_attn)
""",
        ).replace(b, "        p03_scope.finish(_p03)\n" + b)
        return compile(src, self.path, "exec")


class Finder:
    def find_spec(self, fullname, path, target=None):
        if fullname == "vllm_omni.worker.omni_model_runner":
            spec = m.PathFinder.find_spec(fullname, path)
            spec.loader = Loader(fullname, spec.origin)
            return spec


sys.meta_path.insert(0, Finder())
