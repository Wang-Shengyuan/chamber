"""Optional local Torch policies and simulator RNG access. Models are loaded on demand."""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from chamber.rollout.policies import (
    SESSION_HEADER,
    ActionParser,
    JsonHttp,
    SessionMemory,
    _floats,
    default_prompt,
    images_of,
    parse_action_text,
    png_data_url,
    split_reasoning,
)
from chamber.rollout.protocol import PolicyRequest, PolicyResponse


def lane_generators():
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        return []
    generators = [torch.default_generator]
    if torch.cuda.is_initialized():
        generators.append(torch.cuda.default_generators[torch.cuda.current_device()])
    return generators


def load_state_dict(state_ref: Any) -> Mapping[str, Any]:
    """A state dict from a mapping, a `.safetensors` / torch file, or a dir of them."""
    if isinstance(state_ref, Mapping):
        return state_ref
    path = Path(state_ref)
    if path.is_dir():
        files = sorted(path.glob("*.safetensors")) or sorted(path.glob("*.bin"))
    else:
        files = [path]
    out: dict[str, Any] = {}
    for file in files:
        if file.suffix == ".safetensors":
            from safetensors.torch import load_file

            out |= load_file(str(file))
        else:
            import torch

            out |= torch.load(str(file), map_location="cpu", weights_only=True)
    if not out:
        raise FileNotFoundError(f"no weights under {path}")
    return out


def apply_state_dict(model: Any, state: Mapping[str, Any]) -> int:
    """Copy `state` into `model`'s parameters / buffers in place; returns tensors updated.

    PEFT models take adapter-only state dicts (`set_peft_model_state_dict`).
    """
    import torch

    if hasattr(model, "peft_config"):
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(model, dict(state))
        return len(state)
    own = dict(model.named_parameters()) | dict(model.named_buffers())
    unknown = sorted(set(state) - set(own))
    if unknown:
        raise KeyError(f"reload_weights: {len(unknown)} unknown tensors, e.g. {unknown[:3]}")
    with torch.no_grad():
        for name, tensor in state.items():
            own[name].copy_(tensor.to(device=own[name].device, dtype=own[name].dtype))
    return len(state)


# --------------------------------------------------------------------------- local VLM


class _TorchModelMixin:
    """`sleep` (model to CPU + empty the CUDA cache), `wake_up`, in-memory `reload_weights`."""

    model: Any
    device: str
    _version: str

    @property
    def version(self) -> str:
        return self._version

    async def reload_weights(self, version: str, state_ref: Any) -> None:
        def apply() -> None:
            apply_state_dict(self.model, load_state_dict(state_ref))

        await asyncio.to_thread(apply)
        self._version = version

    async def sleep(self, level: int = 1) -> None:
        import torch

        def offload() -> None:
            self.model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        await asyncio.to_thread(offload)

    async def wake_up(self) -> None:
        await asyncio.to_thread(self.model.to, self.device)


class LocalTorchVlmPolicy(_TorchModelMixin):
    """An in-process Hugging Face VLM (Qwen2.5-VL / Qwen3.5 / any chat-template VLM).

    `infer_batch` builds one chat per request (frames + `default_prompt`, or
    `prompt_builder(request, info) -> messages`), left-pads the batch, samples with
    `generate`, and returns each row's exact prompt ids (padding removed), sampled ids
    (up to EOS) and their log-probabilities under the sampling distribution.
    """

    def __init__(
        self,
        model: Any,
        processor: Any,
        *,
        device: str = "cuda",
        prompt_builder: Callable[[PolicyRequest, Mapping[str, Any]], list[dict[str, Any]]]
        | None = None,
        action_parser: ActionParser = parse_action_text,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        chat_template_kwargs: Mapping[str, Any] | None = None,
        version: str = "v0",
    ) -> None:
        import torch  # noqa: F401 - fail early without torch

        self.model = model.to(device).eval()
        self.processor = processor
        self.device = device
        self.prompt_builder = prompt_builder
        self.action_parser = action_parser
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self._version = version
        self.memory = SessionMemory()

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        *,
        lora: str | None = None,
        device: str = "cuda",
        torch_dtype: str = "bfloat16",
        **kwargs: Any,
    ) -> "LocalTorchVlmPolicy":
        import torch
        import transformers

        processor = transformers.AutoProcessor.from_pretrained(model_id, padding_side="left")
        dtype = getattr(torch, torch_dtype)
        model = None
        for name in (
            "AutoModelForImageTextToText",
            "AutoModelForVision2Seq",
            "AutoModelForCausalLM",
        ):
            auto = getattr(transformers, name, None)
            if auto is None:
                continue
            try:
                model = auto.from_pretrained(model_id, torch_dtype=dtype)
                break
            except (ValueError, KeyError):
                continue
        if model is None:
            raise ValueError(f"no transformers auto class loads {model_id}")
        if lora:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, lora, is_trainable=False)
        return cls(model, processor, device=device, **kwargs)

    def _messages(self, request: PolicyRequest) -> list[dict[str, Any]]:
        info = self.memory.info(request)
        if self.prompt_builder is not None:
            return self.prompt_builder(request, info)
        content: list[dict[str, Any]] = [
            {"type": "image", "image": frame} for frame in images_of(request.observation).values()
        ]
        content.append({"type": "text", "text": default_prompt(request, info)})
        return [{"role": "user", "content": content}]

    def _generate(self, requests: Sequence[PolicyRequest]) -> list[PolicyResponse]:
        import torch

        chats = [self._messages(r) for r in requests]
        texts = [
            self.processor.apply_chat_template(
                c, tokenize=False, add_generation_prompt=True, **self.chat_template_kwargs
            )
            for c in chats
        ]
        try:
            from PIL import Image as _PilImage
        except ImportError:
            _PilImage = None

        def _as_image(img: Any) -> Any:
            if _PilImage is not None and hasattr(img, "ndim") and getattr(img, "ndim", 0) == 3:
                return _PilImage.fromarray(img)
            return img

        images = [
            [
                _as_image(part["image"])
                for m in c
                for part in m["content"]
                if part.get("type") == "image"
            ]
            for c in chats
        ]
        inputs = self.processor(
            text=texts, images=images if any(images) else None, padding=True, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=max(self.temperature, 1e-5),
                output_scores=True,
                return_dict_in_generate=True,
            )
            scores = self.model.compute_transition_scores(
                out.sequences, out.scores, normalize_logits=True
            )
        n_prompt = inputs["input_ids"].shape[1]
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        eos = tokenizer.eos_token_id
        pad = tokenizer.pad_token_id
        stop = {t for t in (eos if isinstance(eos, list) else [eos]) if t is not None}
        responses = []
        for row, request in enumerate(requests):
            mask = inputs["attention_mask"][row].bool()
            prompt_ids = inputs["input_ids"][row][mask].tolist()
            ids, lps = [], []
            for tok, lp in zip(
                out.sequences[row, n_prompt:].tolist(), scores[row].tolist(), strict=True
            ):
                if tok == pad and tok not in stop:
                    break
                ids.append(int(tok))
                lps.append(float(lp))
                if tok in stop:
                    break
            text = tokenizer.decode(ids, skip_special_tokens=True)
            reasoning, _ = split_reasoning(text)
            resp_info: dict[str, Any] = {"text": text}
            if reasoning:
                resp_info["reasoning"] = reasoning
            responses.append(
                PolicyResponse(
                    action=self.action_parser(text, request),
                    prompt_ids=prompt_ids,
                    response_ids=ids,
                    logprobs=lps,
                    policy_version=self.version,
                    info=resp_info,
                )
            )
        return responses

    async def infer_batch(
        self, requests: Sequence[PolicyRequest], *, routing_key: str | None = None
    ) -> list[PolicyResponse]:
        return await asyncio.to_thread(self._generate, list(requests))


# --------------------------------------------------------------------------- VLA


class VlaPolicyClient(_TorchModelMixin):
    """Batched continuous action-chunk VLA: an HTTP policy server or an in-process model.

    HTTP mode posts `{"observations": [{"images": {cam: <png data url>}, "state": [...],
    "prompt": <instruction>, "session_id": ...}, ...]}` to `server_url + batch_path` and
    reads `{"actions": [<chunk: list of action vectors>, ...]}`. In-process mode calls
    `model.predict_action_chunk(batch)` (LeRobot's policy API) on a torch batch of
    `camera_map` images (`B x 3 x H x W`, float in [0, 1]), `observation.state`
    (`B x D`) and `task` (the instructions), through optional `preprocess` /
    `postprocess` callables (LeRobot's normalizing processors). `n_action_steps` trims
    each chunk (receding horizon).
    """

    def __init__(
        self,
        *,
        server_url: str | None = None,
        model: Any = None,
        batch_path: str = "/infer_batch",
        control_url: str | None = None,
        reload_path: str | None = None,
        sleep_path: str | None = None,
        wake_path: str | None = None,
        camera_map: Mapping[str, str] | None = None,
        state_key: str = "observation.state",
        preprocess: Callable[[Any], Any] | None = None,
        postprocess: Callable[[Any], Any] | None = None,
        n_action_steps: int | None = None,
        device: str = "cuda",
        timeout_s: float = 120.0,
        version: str = "v0",
        http: JsonHttp | None = None,
    ) -> None:
        if (server_url is None) == (model is None):
            raise ValueError("VlaPolicyClient needs exactly one of server_url= or model=")
        self.server_url = server_url.rstrip("/") if server_url else None
        self.model = model
        self.batch_path = batch_path
        self.control_url = (control_url or self.server_url or "").rstrip("/")
        self.reload_path, self.sleep_path, self.wake_path = reload_path, sleep_path, wake_path
        self.camera_map = dict(camera_map or {})
        self.state_key = state_key
        self.preprocess, self.postprocess = preprocess, postprocess
        self.n_action_steps = n_action_steps
        self.device = device
        self.http = http or JsonHttp(timeout_s=timeout_s)
        self._version = version
        self.memory = SessionMemory()

    @classmethod
    def from_lerobot_pretrained(
        cls,
        path: str,
        *,
        policy_type: str = "pi05",
        device: str = "cuda",
        compile_model: bool = False,
        tokenizer_name: str | None = None,
        **kwargs: Any,
    ) -> "VlaPolicyClient":
        """A LeRobot policy (`lerobot.policies.<type>`) with its pre/post processors."""
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        policy_cls = get_policy_class(policy_type)
        load_kw: dict[str, Any] = {}
        try:
            from lerobot.configs.policies import PreTrainedConfig

            cfg = PreTrainedConfig.from_pretrained(path)
            if hasattr(cfg, "compile_model"):
                cfg.compile_model = compile_model
            load_kw["config"] = cfg
        except Exception:  # noqa: BLE001 - fall back to default from_pretrained
            cfg = None
        model = policy_cls.from_pretrained(path, **load_kw).to(device).eval()
        pre_overrides: dict[str, Any] = {"device_processor": {"device": device}}
        if tokenizer_name:
            pre_overrides["tokenizer_processor"] = {"tokenizer_name": tokenizer_name}
        try:
            pre, post = make_pre_post_processors(
                cfg or model.config, pretrained_path=path, preprocessor_overrides=pre_overrides
            )
        except TypeError:  # older LeRobot signatures
            try:
                pre, post = make_pre_post_processors(model.config, pretrained_path=path)
            except TypeError:
                pre = post = None
        return cls(model=model, preprocess=pre, postprocess=post, device=device, **kwargs)

    # ------------------------------------------------------------------ inference

    def _trim(self, chunk: Any) -> Any:
        return chunk[: self.n_action_steps] if self.n_action_steps else chunk

    async def infer_batch(
        self, requests: Sequence[PolicyRequest], *, routing_key: str | None = None
    ) -> list[PolicyResponse]:
        infos = [self.memory.info(r) for r in requests]
        if self.model is not None:
            chunks = await asyncio.to_thread(self._predict, requests, infos)
        else:
            chunks = await self._post(requests, infos, routing_key)
        return [PolicyResponse(action=self._trim(c), policy_version=self.version) for c in chunks]

    async def _post(
        self, requests: Sequence[PolicyRequest], infos: Sequence[Mapping[str, Any]], key: str | None
    ) -> list[Any]:
        import numpy as np

        payload = {
            "observations": [
                {
                    "images": {k: png_data_url(v) for k, v in images_of(r.observation).items()},
                    "state": _floats(r.observation.get("proprio", [])),
                    "prompt": info.get("instruction", ""),
                    "session_id": r.session_id,
                }
                for r, info in zip(requests, infos, strict=True)
            ]
        }
        headers = {SESSION_HEADER: key} if key else {}
        data = await self.http.post(f"{self.server_url}{self.batch_path}", payload, headers)
        actions = data["actions"]
        if len(actions) != len(requests):
            raise RuntimeError(f"VLA server returned {len(actions)} chunks for {len(requests)}")
        return [np.asarray(a, dtype=np.float32) for a in actions]

    def _predict(
        self, requests: Sequence[PolicyRequest], infos: Sequence[Mapping[str, Any]]
    ) -> list[Any]:
        import numpy as np
        import torch

        batch: dict[str, Any] = {}
        cams = self.camera_map or {
            k: f"observation.images.{k}" for k in images_of(requests[0].observation)
        }
        for cam, key in cams.items():
            frames = np.stack([np.asarray(r.observation[cam]) for r in requests])
            batch[key] = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(255.0)
        states = np.stack(
            [np.asarray(r.observation.get("proprio", []), np.float32) for r in requests]
        )
        batch[self.state_key] = torch.from_numpy(states)
        batch["task"] = [str(i.get("instruction", "")) for i in infos]
        batch = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in batch.items()}
        if self.preprocess is not None:
            batch = self.preprocess(batch)
        with torch.inference_mode():
            chunk = self.model.predict_action_chunk(batch)
        if self.postprocess is not None:
            chunk = self.postprocess(chunk)
        return list(chunk.float().cpu().numpy())

    # ------------------------------------------------------------------ control

    async def reload_weights(self, version: str, state_ref: Any) -> None:
        if self.model is not None:
            await super().reload_weights(version, state_ref)
            return
        if self.reload_path:
            await self.http.post(
                f"{self.control_url}{self.reload_path}",
                {"version": version, "path": str(state_ref)},
            )
        self._version = version

    async def sleep(self, level: int = 1) -> None:
        if self.model is not None:
            await super().sleep(level)
        elif self.sleep_path:
            await self.http.post(f"{self.control_url}{self.sleep_path}", {"level": level})

    async def wake_up(self) -> None:
        if self.model is not None:
            await super().wake_up()
        elif self.wake_path:
            await self.http.post(f"{self.control_url}{self.wake_path}", {})

    async def close(self) -> None:
        await self.http.aclose()
