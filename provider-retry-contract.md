# Provider Retry Contract —— 解析失败、重试计数与重问消息构造的跨 Provider 契约

> 分析对象：本仓库工作树（分支 `task/103`，基线提交 `b01fff4`，包版本 `1.18.0`）。
> 结论基于对**实际运行代码**的逐文件阅读、用真实 v2 重试循环与真实 provider handler 做的桩验证，以及仓库自带测试的实跑结果。
>
> 证据标记：
> - **【代码】** 静态阅读，附 `文件:行号`（路径相对仓库根）。
> - **【桩验】** 在本机 `uv` 环境（Python 3.12、pydantic 2.11.7、tenacity 9.1.2、openai 2.54.0）中，用真实 `retry_sync_v2` / `patch_v2` / 真实 handler + 桩响应对象（部分 provider SDK 缺失，用最小内存 stub 模拟其类型边界）执行得到。
> - **【测试】** 仓库测试在本环境实跑：重试核心三件套 **31 passed**；`tests/core/test_retry_http_semantics.py`  loopback HTTP **64 passed**（含 OpenAI 与 Anthropic 两套参数，dev extra 下 anthropic 2.3.0 已安装，Anthropic 形态服务器 + 真实 SDK 客户端）；anthropic/mistral handler + retry budget + 注册统一测试 **315 passed, 1 skipped**。
> - **【待证】** 依赖真实 provider、密钥或未安装 SDK，离线代码与桩不能定论的范围，见第 7 节。

---

## 0. 一句话结论（TL;DR）

1. **公开 API 已全部迁移到 v2 运行时**。`instructor/__init__.py` 的懒加载表把 `Instructor`、`from_openai`、`from_anthropic`、`from_provider`、`patch`、`Mode`、`Provider` 等全部指向 `instructor/v2/...`（`instructor/__init__.py:138-201`）；顶层 `instructor/core/retry.py`、`instructor/core/patch.py`、`instructor/mode.py`、`instructor/auto_client.py`、`instructor/utils/providers.py` 都是 re-export shim。旧文档/CLAUDE.md 描述的顶层 `client.py`/`retry.py`/`patch.py`/`process_response.py` 在本树中不存在，真实契约以 `instructor/v2/` 为准。

2. **统一重试循环只重试 4 类解析异常**：
   `pydantic.ValidationError`、`json.JSONDecodeError`、`AsyncValidationError`、`ResponseParsingError`
   （`instructor/v2/core/retry.py:59-64`）。整数 `max_retries=N` 的语义是**首次尝试之后的重试次数**，总 Instructor 尝试数 = `N+1`（`stop_after_attempt(max(N,0)+1)`，`retry.py:208` 与 `529`）。

3. 用户问题中的现象——**"相同的重试上限，模型没有调用工具或返回空结果时，有的路径只尝试一次"**——在代码中有**三种性质完全不同的成因**：
   - **路径 A：空/无调用被翻译成可重试异常** → 按 `N+1` 次尝试重试，且 `reask_handler` 会把错误反馈构造进下一轮消息。代表：OpenAI 全家桶 TOOLS/JSON/PARALLEL、Anthropic TOOLS、Mistral 单模型 TOOLS、Writer TOOLS、Cohere、Gemini 旧 SDK TOOLS/JSON、Bedrock TOOLS/JSON。
   - **路径 B：空/无调用被翻译成重试元组之外的异常**（裸 `AssertionError` / 裸 `ValueError` / `AttributeError` / `IndexError` 等）→ tenacity 谓词不匹配，**只发起 1 次 API 调用**，异常被外层包成 `InstructorRetryException(n_attempts=1, failed_attempts=[])`（经统一循环时）或**原样抛出**（xAI 自研工厂）。代表：**GenAI TOOLS 的裸 `assert`**、**OpenAI TOOLS 的 refusal 分支抛 `AssertionError`**、**xAI registry handler 与 `from_xai` 主模式的裸 `ValueError`**、**VertexAI 单模型 TOOLS 的链式索引 `AttributeError`**。
   - **路径 C：解析器不抛错，直接返回空列表/空迭代器** → 循环视为成功并立即返回，**只尝试 1 次**，调用方拿到 `[]` 或空 generator/iterator，且没有任何异常或 `failed_attempts`。代表：**Anthropic `PARALLEL_TOOLS`、VertexAI `PARALLEL_TOOLS` 的 `from_response` 零 tool_use 返回空生成器**（Anthropic 已在完整 `patch_v2` 包装层桩验）、**xAI `PARALLEL_TOOLS` 工厂分支**（工厂端到端桩验）、以及 Mistral/Anthropic/Vertex handler 中同类"零调用返回 `iter([])`"的分支。对照：**OpenAI `PARALLEL_TOOLS` 同样零调用时显式抛 `ResponseParsingError`，会正常重试**（包装层桩验 `n=2`）。

4. **入口默认值不一致**：高级客户端 `Instructor.create(..., max_retries=3)`（`instructor/v2/core/client.py:562`），而被补丁的底层 create 包装函数默认 `max_retries=1`（`instructor/v2/core/patch.py:247`、`377`），兼容函数 `retry_sync/retry_async` 默认也是 1（`retry.py:418`、`448`）。`from_*` 工厂返回的 `Instructor` 经 `Instructor.create` 显式转发该参数，所以文档主路径默认是 **3 次重试（最多 4 次尝试）**；直接 `instructor.patch(client)` 后调用 `client.chat.completions.create(...)` 且不传参时默认只有 **1 次重试（最多 2 次尝试）**。

5. **xAI 是唯一绕开统一重试循环的 provider 工厂**：`from_xai`（也是 `from_provider("xai/...")` 的落点，`instructor/v2/auto_client.py:1296-1341`）使用自研 `create/acreate` 闭包内联 `sample()/parse()` 与校验；`max_retries` 被 pop 后**仅 `PARALLEL_TOOLS` 分支使用**，TOOLS / JSON_SCHEMA / MD_JSON 三个主模式完全不重试、不构造 reask、不包 `InstructorRetryException`（【桩验】`max_retries=3` 时空响应仍只 1 次 `sample`，裸 `ValueError` 透出）。

---

## 1. 调用链、两层预算与重试计数

### 1.1 真实调用链（公开 `from_*` 路径）

```
用户: client.create(response_model=..., messages=..., max_retries=N, ...)
  └─ Instructor.create                         instructor/v2/core/client.py:558-589
       （默认 max_retries=3；合并 client 级 hooks；_strict_kwargs；转发全部参数）
       └─ create_fn = patch_v2(原始 SDK create, provider, mode) 产物
            └─ new_create_sync / new_create_async   instructor/v2/core/patch.py:244-361 / 364-491
                 1. pop cache/cache_namespace/cache_ttl、注入 default_model
                 2. mode_registry.get_handlers(provider, mode)
                 3. 非 parallel 模式先 prepare_response_model(response_model)   patch.py:284-287
                 4. handlers.request_handler(response_model, kwargs)  ← 只执行一次
                      （注入 tools/tool_choice、response_format、system 提示、messages→contents 等）
                 5. message_converter（多模态）、handle_templating
                 6. 缓存查询
                 7. retry_sync_v2 / retry_async_v2(
                        func=原始 SDK 绑定方法, kwargs=isolate_retry_kwargs(new_kwargs), ...)
                      instructor/v2/core/retry.py:151 / 472
```

关键时序事实【代码】：

- **`request_handler` 在整个重试生命周期中只运行一次**（`patch.py:290-292`）。重试之间只有 `reask_handler` 改 `kwargs`（`retry.py:361-365`、`665-669`）。因此首轮注入的 `tools`、`tool_choice`、`response_format`、system schema 指令等在后续尝试中保持不变；reask 只负责追加纠错消息。
- 传给循环的 `func` 是补丁前捕获的**原始 SDK 可调用对象**（`patch.py:205-212`：`func = client.chat.completions.create` 后才替换属性；各 provider 工厂同理传 `client.messages.create` 等）。SDK 自身的传输重试（如 OpenAI/Anthropic SDK 的 `max_retries`）发生在 `func` 内部，对 Instructor 循环不可见。
- `response_model is None` 时循环直接 `return func(*args, **kwargs)`，**完全没有 Instructor 级重试**（`retry.py:195-197`、`516-518`）。

### 1.2 入口与默认 `max_retries`

| 入口 | 参数默认 | 实际语义 | 证据 |
|---|---|---|---|
| `instructor.from_openai/from_anthropic/...` 返回的 `Instructor/AsyncInstructor.create` | `max_retries=3` | 整数策略下最多 4 次 Instructor 尝试 | `v2/core/client.py:562`（同步实现）、`857`（async 覆盖）；overload 见 `511/524/537/550` |
| `Instructor.create_partial / create_iterable` | `max_retries=3` | 同上，但强制 `stream=True` 并把模型包成 `Partial[T]` / `Iterable[T]` | `client.py:625,637`、`682,693` |
| `Response.create`（Responses API 辅助对象） | `max_retries=3` | 转发到 `Instructor.create` | `client.py:98-120`、`262-284` |
| `instructor.patch(client, mode=...)` 后直接调用被补丁的 `client.chat.completions.create(...)` | 包装函数签名默认 `1` | 最多 2 次尝试（不传参时） | `v2/core/patch.py:247`（sync）、`377`（async） |
| `instructor.patch(create=fn, ...)` / `patch_v2` 直接调用 | 同上 `1` | 同上 | `patch.py:83-117`、`123-153` |
| 兼容 API `instructor.core.retry.retry_sync/retry_async` | `1` | 最多 2 次尝试 | `retry.py:418`、`448` |
| `from_xai` 自研闭包 `create/acreate` | 形参从 `call_kwargs` pop，默认 `3`，但**仅 PARALLEL_TOOLS 使用** | 主模式忽略该值 | `v2/providers/xai/client.py:414`、`246`、`537-547` |

> 文档 `docs/concepts/retrying.md:10-44` 明确区分了"SDK 请求计数"与"Instructor 提取尝试计数"，并给出 `max_retries=2` ⇒ 最多 3 次 Instructor 尝试的表述；该文档描述的计数契约与本分析的代码/实测一致。

### 1.3 计数公式与 tenacity 行为

整数策略的构造（sync，`retry.py:207-216`；async 同构 `528-537`）：

```python
stop_condition = stop_after_attempt(max(max_retries, 0) + 1)
timeout = kwargs.get("timeout")
if isinstance(timeout, (int, float)):
    stop_condition = stop_condition | stop_after_delay(timeout)
max_retries_instance = Retrying(
    stop=stop_condition,
    retry=retry_if_exception_type(_RETRYABLE_PARSE_ERRORS),
    reraise=True,
)
```

由此得到计数契约：

| 传入 `max_retries` | stop_after_attempt | 全部失败且异常可重试时的 Instructor 尝试数 | `FailedAttempt` 条数 |
|---|---|---|---|
| 未传（`Instructor.create` 主路径） | 4 | 4 | 4（耗尽时） |
| `3` | 4 | 4 | 4 |
| `2` | 3 | 3 | 3（`tests/core/test_retry_json_mode.py:57-59` 断言 `n_attempts==3`、`failed_attempts==3`，【测试】通过） |
| `1` | 2 | 2 | 2 |
| `0` | 1 | 1 | 1 |
| 负数 | `max(n,0)+1 = 1` | 1 | 1 |
| 自定义 `Retrying/AsyncRetrying` 实例 | 由用户策略决定 | 由用户策略决定；`max_attempts` 元数据为 `None`（`retry.py:67-68`） | 仍只记录循环内捕获的解析失败 |

两个叠加项【代码】+【测试】（`tests/core/test_retry_http_semantics.py`，64 passed）：

- **数字 `timeout` 同时是 SDK 超时参数和循环的 elapsed stop 条件**；`stop_after_delay` 在一次失败之后、下一次尝试之前判定，**不会中断正在进行的 HTTP 请求、SDK backoff 或用户校验**。`test_numeric_timeout_is_not_a_deadline` 用 429 + `Retry-After: 0.15` + `timeout=0.05` 证明实际耗时 ≥0.15s，且首轮解析再失败后因 delay 条件只留下 `n_attempts=1`。SDK 的 `httpx.Timeout` 对象不会启用该 elapsed 条件（`docs/concepts/retrying.md:52-66`）。
- **自定义 tenacity 策略原样使用**（`retry.py:217-218`、`538-539`），不附加 Instructor 的异常谓词/stop/wait，因此可以重试 SDK 错误；`test_custom_policy_can_retry_sdk_exhaustion` 证明自定义 `Retrying(stop=stop_after_attempt(2))` 对持续 500 的 SDK 耗尽做 2 次 Instructor 尝试（每次内部还有 SDK 自己的重试）。

### 1.4 与 SDK 传输重试的边界（HTTP 语义矩阵实测）

`tests/core/test_retry_http_semantics.py` 用本地 loopback HTTP 服务器 + 真实 openai/anthropic SDK 客户端（无密钥、无 mock）固化了两层计数，【测试】64 passed。关键行（参数表 `184-207`）：

| 场景（`max_retries=2`） | Instructor 尝试 `completion:kwargs` 数 | 实际 HTTP 请求数 | 终态 |
|---|---|---|---|
| 首次 200 合法 | 1 | 1 | 成功 |
| 429 后 SDK 重试得 200 | 1 | 2（SDK 内部重试） | 成功，Instructor 无感 |
| 持续 429，SDK `max_retries=2` | **1** | 3 | `InstructorRetryException`，`__cause__` 为 `openai.RateLimitError`，`completion:error` 恰好 1 次 |
| 持续 500 且 SDK `max_retries=0` | 1 | 1 | IRE 包 `InternalServerError` |
| 400 | 1 | 1（SDK 不重试 400） | IRE 包 `BadRequestError` |
| 首次畸形 `{`，二次合法 | 2 | 2 | 成功；末次请求 messages 比首次长 |
| 持续 schema 校验失败 | 3 | 3 | IRE，`n_attempts=3`，3 条 FailedAttempt |
| `429→200(畸形)→500→200(合法)` | 2 | 4 | 成功；SDK 重试与 Instructor 重试交错，不可用乘积估算 |
| 读超时 `delay=0.3, timeout=0.05` | 1 | `sdk_retries+1` | IRE 包 `APITimeoutError` |
| async 任务取消 | 1 | 1 | `CancelledError` 直透，无 error/last_attempt 钩子 |

这张表就是"重试计数契约"的事实基准：**Instructor 的 `max_retries` 从不重试 API/传输异常**（因为 tenacity 谓词只认 4 类解析异常，而 API 异常在 `func` 调用处被 re-raise，`retry.py:239-260`）；传输层重试是各 SDK 自己的预算。`failed_attempts` 只记录解析失败，不记录传输失败（`retry.py:320-326`）。

---

## 2. 错误分类契约：哪些失败会计数重试，哪些只试一次

### 2.1 可重试集合与异常层级

`_RETRYABLE_PARSE_ERRORS`（`retry.py:59-64`）：

```python
_RETRYABLE_PARSE_ERRORS = (
    ValidationError,            # pydantic.ValidationError（含 model_validate_json、字段 validator）
    json.JSONDecodeError,       # 裸 json.loads / 部分旧路径
    AsyncValidationError,       # instructor 自定义（ValueError + InstructorError）
    ResponseParsingError,       # instructor 自定义（ValueError + InstructorError）
)
```

异常层级（`instructor/v2/core/errors.py`）：

- `InstructorError(Exception)`（`:22`）→ `InstructorRetryException`（`:215`，携带 `n_attempts`、`last_completion`、`messages`、`create_kwargs`、`failed_attempts`）；`TokenBudgetError(InstructorRetryException)`（`:285`）→ `TokenBudgetExceeded`（`:313`）。
- `IncompleteOutputException(InstructorError)`（`:163`）——**不是** `ValueError`。
- `ResponseParsingError(ValueError, InstructorError)`（`:530`）、`AsyncValidationError(ValueError, InstructorError)`（`:504`）。

关键推论：**`ResponseParsingError` 虽然是 `ValueError` 子类，但 tenacity 按元组里的具体类做 `isinstance` 匹配；反过来，代码里直接 `raise ValueError(...)` / `raise AssertionError(...)` / `raise AttributeError(...)` 不会被匹配**，即使它们语义上也是"解析失败"。

### 2.2 一次尝试内的异常分流（sync，async 同构）

解析块的结构（`retry.py:275-368`）：

```
try:
    parsed = handlers.response_parser(...)
    return _finalize_parsed_response(...)          # 成功返回
except IncompleteOutputException:
    raise                                          # ① 特殊直透
except _RETRYABLE_PARSE_ERRORS as e:
    failed_attempts.append(FailedAttempt(...))     # ② 记录
    budget_error = _budget_error(...)             # ③ 预算可能提前终止
    hooks.emit_parse_error(...)
    if budget_error is not None: raise budget_error from e
    kwargs = handlers.reask_handler(...)          # ④ 构造下一轮消息
    raise                                          # ⑤ 交给 tenacity 决定是否再来一轮
```

外层兜底（`retry.py:370-397`）：

```python
except (IncompleteOutputException, TokenBudgetError):
    raise                                          # ①/③ 不包 IRE
except Exception as e:
    hooks.emit_completion_last_attempt(...)
    raise InstructorRetryException(str(e), ..., n_attempts=last_attempt_number,
                                   messages=extract_messages(kwargs),
                                   create_kwargs=kwargs,
                                   failed_attempts=failed_attempts) from e
```

因此失败信号的最终分类：

| 失败信号 | 典型来源 | tenacity 是否重试 | 尝试数（cap=N） | 最终形态 | `failed_attempts` |
|---|---|---|---|---|---|
| pydantic `ValidationError` | `model_validate_json/validate`、字段/模型 validator | 是 | `N+1` | 耗尽后 `InstructorRetryException`，`__cause__` 为最后一个 ValidationError | 每轮 1 条 |
| `json.JSONDecodeError` | 非 strict 的 `json.loads` | 是 | `N+1` | 同上（回归 #1856，`tests/core/test_retry_json_mode.py`） | 每轮 1 条 |
| `ResponseParsingError` | 各 provider handler 的"无 choice / 无 tool call / 无文本 / 结构不符" | 是 | `N+1` | 同上 | 每轮 1 条 |
| `AsyncValidationError` | 异步校验工作流 | 是 | `N+1` | 同上 | 每轮 1 条 |
| 裸 `AssertionError` | **GenAI `parse_genai_tools` 的结构断言**；**OpenAI handler 的 refusal 分支** | **否** | **1** | 经统一循环时包成 IRE，`n_attempts=1`、`failed_attempts=[]`，`__cause__` 为 AssertionError | 0 |
| 裸 `ValueError`（非 `ResponseParsingError`） | **xAI handler/factory 的空响应分支**；JSON 提取器的超限/深度保护（`v2/core/json.py:30,42,50,56`） | **否** | **1** | 同上；xAI 工厂主模式则**原样抛出** | 0（统一循环路径） |
| `AttributeError/IndexError/KeyError/TypeError` | **VertexAI 链式索引无 function_call**；GenAI 断言被 `-O` 剥离后的后续访问；各类桩/网关异形响应 | **否** | **1** | 包成 IRE（或在 reask 构造中二次抛出） | 可能有 1 条已记录的前序解析错误 |
| `IncompleteOutputException` | `finish_reason=length` / Anthropic `stop_reason=max_tokens` / 流式截断 | **否（代码显式直透）** | 1 | **原样抛出**，不包 IRE（回归 #2273，`tests/test_incomplete_output_exception.py`，【测试】） | 0 |
| `TokenBudgetExceeded` | `token_budget` 累计用量触顶 | 否（预算即终止） | ≤ `N+1` | 原样抛出（`TokenBudgetError` 子类，外层特殊放行） | 含失败记录 |
| SDK/HTTP 异常（`RateLimitError`、`APITimeoutError`、`InternalServerError`、`BadRequestError`…） | `func(...)` 调用 | 否（谓词不匹配） | Instructor 侧 1（SDK 内部重试另计） | IRE 包原始 SDK 异常；xAI 工厂原样抛出 | 0 |
| `asyncio.CancelledError` | 应用取消 | 否 | 1 | 直透，无钩子 | 0 |
| 解析成功但结果为空 | 解析器返回 `[]` / 空 generator / 空 `ListResponse` | — | **1（成功返回）** | 调用方得到空集合 | — |

### 2.3 分类矩阵的桩验结果（真实循环 + 假 registry）

用 monkeypatch 式替换 `mode_registry.get_handlers` 注入可控 parser，对 `retry_sync_v2(max_retries=2)` 实测【桩验】：

```
ValidationError always   -> IRE n=3 failed=3 calls=3 cause=ValidationError
JSONDecodeError always   -> IRE n=3 failed=3 calls=3 cause=JSONDecodeError
ResponseParsingError     -> IRE n=3 failed=3 calls=3 cause=ResponseParsingError
AssertionError           -> IRE n=1 failed=0 calls=1 cause=AssertionError
plain ValueError         -> IRE n=1 failed=0 calls=1 cause=ValueError
AttributeError           -> IRE n=1 failed=0 calls=1 cause=AttributeError
IncompleteOutputException-> RAW IncompleteOutputException（未包装）calls=1
func RuntimeError        -> IRE n=1 failed=0 calls=1 cause=RuntimeError
parser returns []        -> OK ListResponse calls=1
parser returns iter([])  -> OK list_iterator calls=1
```

这与 `tests/v2/test_retry_runtime.py` 中 `test_retry_sync_v2_retries_parse_errors`（参数化 JSONDecodeError/ResponseParsingError）、`test_retry_sync_v2_integer_max_retries_counts_retries`（`max_retries=1` 时 parser 调用 2 次）、`test_retry_async_v2_stops_after_one_attempt_when_retry_is_disabled` 等固化的契约一致（该文件所属 31 个测试【测试】全绿）。

### 2.4 流式路径的额外时序风险（与本主题相关）

- 非流式普通模型：handler 内部 `list(generator)` 把流式 JSON 消费完，校验异常在 `response_parser` 调用栈内抛出，**受同一重试循环管辖**（如 `openai/handlers.py:714-723`、`anthropic/handlers.py:314-329`）。
- `Partial[...]` / `Iterable[...]`：`parse_response` 直接把生成器返回给循环，真正的逐块校验发生在**调用方消费流时**，即重试循环已经返回之后。同步路径对 `PartialBase` 有一次"首块预取 + replay 包装"（`retry.py:285-301`，目的是在把流交给调用方前先触发首轮解析并保证清理），**async 路径没有对应预取块**（`retry.py:596-614` 直接返回 parser 结果）。因此"流式 + 模型不产出/产出坏 JSON"的重试行为不能简单套用第 1 节计数表；`tests/test_streaming_reask_bug.py`（针对旧 `instructor.processing.response.handle_reask_kwargs` 的 Stream 无 `choices` 崩溃，issue #1991）与 `tests/v2/test_iterable_stream_cleanup.py` 等覆盖了其中一部分，但端到端流式重试计数属于**【待证】**范围（第 7 节第 7 条）。

---

## 3. 后续请求消息构造契约（reask 如何改变下一轮请求）

### 3.1 隔离、拷贝与累积

- 循环入口对 `kwargs` 做 `isolate_retry_kwargs`：顶层浅拷贝，并对 `messages` / `contents` / `chat_history` 三个列表键各做一次 `list(...)` 浅拷贝（`v2/core/messages.py:76-83`；调用点 `retry.py:200`，包装层还先做了一次 `patch.py:350/480`）。目的：reask 对列表的 `append/extend` 不污染调用方传入的列表。
- 但**列表内的 dict/对象仍是共享引用**；需要深改消息元素的 prepare 路径使用 `copy_messages_for_mutation`（`messages.py:57-73`，如 OpenAI JSON/MD_JSON 的 system 注入，`openai/handlers.py:1003,1067`）。
- 每个 reask handler 内部通常再 `kwargs = kwargs.copy()`（顶层），并返回新 dict；循环把 `kwargs` 重新绑定为返回值（`retry.py:361`）。被追加的消息列表在多轮间**累积**：实测 OpenAI JSON 模式连续两次失败后，第二次请求上下文里的消息序列为 `[user, assistant(空), user(纠错), assistant(空), user(纠错)]`（【桩验】2d；HTTP 测试断言末次请求 `messages` 比首次长，`test_retry_http_semantics.py:244-247`；隔离契约测试断言调用方原列表不变且失败异常上的 `create_kwargs["messages"] is not messages`、长度 +4，`tests/v2/test_retry_isolation_contract.py:209-215,248-272`，【测试】通过）。
- 最终 `InstructorRetryException.messages` 用 `extract_messages(kwargs)` 按 `messages → contents → chat_history → []` 顺序取（`messages.py:47-54`；`retry.py:394,698`），`create_kwargs` 保留完整 kwargs。

### 3.2 各协议使用的消息键与形态

| 协议族 | 请求消息键 | 特殊顶层参数 | reask 写入位置 |
|---|---|---|---|
| OpenAI Chat Completions 及绝大多数 OpenAI 兼容 provider（Azure、Groq、Fireworks、Cerebras、Anyscale、Together、Databricks、DeepSeek、OpenRouter 的 TOOLS/MD_JSON/PARALLEL、LiteLLM） | `messages`（OpenAI message dict） | `tools/tool_choice/response_format` | `kwargs["messages"]` |
| OpenAI Responses API（`RESPONSES_TOOLS`，仅 OpenAI/Azure） | 公开辅助 `Response.create` 把 `input` 归一为 `messages`（`core/client.py:49-62,108`）；工厂用 `client.responses.create(*args, input=messages, **kwargs)` 包装（`v2/providers/openai/client.py:29,35`） | `tools`、`text.format`、`max_output_tokens` | reask 只向 `messages` 追加 **user 消息**（不回放 `response.output` 项） |
| Anthropic Messages（含 Bedrock/Vertex 上的 Anthropic 形态由各自 client 处理） | `messages`（仅 user/assistant；system 在 prepare 时抽出到顶层 `system`，`anthropic/handlers.py:367-374,641-648,797-805`） | `system`、`tools`、`tool_choice`、`output_config/output_format` | `kwargs["messages"]`（Anthropic content block dict） |
| Amazon Bedrock Converse | `messages`（Bedrock 格式 content：`text` / `toolUse` / `toolResult`），响应为 dict | `toolConfig` 等（`_prepare_bedrock_converse_kwargs_internal`） | `kwargs["messages"]`，回放 `response["output"]["message"]` dict |
| Google GenAI（`google.genai`，Provider.GENAI，别名 `google`） | prepare 时把 `messages` 转成 `contents`（SDK `Content/Part` 对象）并 pop `messages`（`genai/handlers.py:258-268,492,563`） | `config=GenerateContentConfig(...)`（含 `system_instruction/tools/tool_config/response_mime_type/response_schema`） | `kwargs["contents"]`（SDK 对象） |
| 旧 Gemini SDK（`google.generativeai`，Provider.GEMINI） | `contents`（dict 形态 `{"role":"model"/"user"/"function","parts":[...]}`，由 `handle_gemini_*` 转换） | generation config / tools | `kwargs["contents"]`（dict） |
| VertexAI（`vertexai`，Provider.VERTEXAI） | `contents`（SDK `gm.Content` 对象，`vertexai_message_list_parser`） | generation config、tools、tool_config | `kwargs["contents"]`（SDK Content） |
| Cohere V2 SDK | `messages` | — | `kwargs["messages"]` |
| Cohere V1 SDK | `chat_history` + 当前 `message` 字符串 | — | reask 把旧 `message` 转入 `chat_history`，新 `message` 设为纠错文案（`cohere/handlers.py:205-212`） |
| Mistral | `messages`（OpenAI 形态） | `tools/tool_choice="any"`、`response_format` | `kwargs["messages"]` |
| Writer | `messages`（其 SDK 走 `client.chat.chat`，但 handler 用 OpenAI 形态 kwargs） | `tools/tool_choice="auto"`、`response_format` | `kwargs["messages"]` |
| Perplexity | `messages`（继承 OpenAI MD_JSON handler） | `response_format={"type":"json_schema","json_schema":{"schema":...}}`（无 name/strict） | `kwargs["messages"]` |
| xAI（**自研工厂**） | 闭包内把 `messages` 经 `_convert_messages` 转成 xAI SDK chat 对象 `x_messages`，在 `client.chat.create(...)` 时**一次性**构造（`xai/client.py:263-266,431-434`） | `chat.proto.tools/tool_choice` | registry reask 只 append OpenAI dict 到 `kwargs["messages"]`；**主模式不调用 reask**；仅 PARALLEL 分支的 `sample_parallel` 每轮用 `retry_kwargs["messages"]` 重新 `_convert_messages`（`xai/client.py:528-535`） |

### 3.3 四种 reask 构造模式（按"失败时模型上一轮说了什么"）

**模式 ①：回放 assistant 原始消息 + 追加 user 纠错（JSON/文本类主流）**

- OpenAI `JSON/JSON_SCHEMA/MD_JSON` → `reask_md_json`：`[dump_message(message), {"role":"user","content":"Correct your JSON ONLY RESPONSE...\n{exception}"}]`（`openai/handlers.py:321-340`）。`dump_message` 会把 `tool_calls` 用 `model_dump()` 序列化、把旧 `function_call` 拼进 content（`messages.py:86-104`）。
- OpenAI `reask_default`（OpenRouter JSON_SCHEMA 在用）：同样回放 + `"Recall the function correctly..."`（`openai/handlers.py:344-375`；`openrouter/handlers.py:39-45`）。
- Mistral JSON_SCHEMA：回放 `{"role":"assistant","content": message.content}`（无 choice 时跳过）+ user 纠错（`mistral/handlers.py:469-492`）。
- Writer JSON：`_extract_reask_message` 尽力 dump 助手消息 + 引用旧 content 的纠错（`writer/handlers.py:33-93`）。
- Perplexity：有 choices 才 `dump_message`，再追加 JSON 纠错（`perplexity/handlers.py:15-37`）。
- Bedrock JSON：**直接回放 Bedrock 响应里的 `response["output"]["message"]` dict** + user content block `[{"text": "Correct your JSON ONLY RESPONSE..."}]`（`bedrock/handlers.py:125-148`）。
- VertexAI JSON：回放 `response.candidates[0].content`（SDK Content）+ 由 dict 转换的 user 消息，文案引用 `response.text`（`vertexai/handlers.py:124-144`）。
- **Anthropic JSON / JSON_SCHEMA 是变体**：**不回放 assistant 消息**，只追加一条 user 消息，内容把最后一个 text block 原文嵌进纠错文案（`anthropic/handlers.py:675-689`、`862-876`）。这会在消息序列末尾形成连续两条 user 轮（原任务 user + 纠错 user）；loopback 假服务器不校验角色交替，真实 Anthropic API 是否接受该形态属于【待证】（第 7 节第 2 条）。

**模式 ②：回放 assistant 工具调用 + 为每个 tool_use 补 `tool`/`tool_result` 错误（工具类协议正确续接）**

- OpenAI Chat TOOLS / PARALLEL_TOOLS → `reask_tools`：回放 `dump_message(message)`；对每个 `tool_call` 追加 `{"role":"tool","tool_call_id":...,"name":...,"content":"Validation Error..."}`（`openai/handlers.py:196-225`）。
- Mistral TOOLS：同构（`mistral/handlers.py:328-362`）。
- Anthropic TOOLS / PARALLEL：把响应每个 content block `model_dump(exclude_none=True)` 组成 `{"role":"assistant","content":[...]}` 回放；收集**所有** `tool_use` id，对每个 id 追加一个 `{"type":"tool_result","tool_use_id":...,"content":错误文案,"is_error":True}` block（`anthropic/handlers.py:454-487`；注释说明覆盖 #2485 的多 tool_use 400 问题）。
- Bedrock TOOLS：回放 `response["output"]["message"]`，找到**第一个** `toolUse.toolUseId`，追加 `toolResult`（`status:"error"`）block（`bedrock/handlers.py:160-192`）。单模型 TOOLS 只有一个工具，足够；多 toolUse 并行场景 Bedrock 未注册 PARALLEL 模式。
- Gemini 旧 SDK TOOLS（存在 function_call 时）：构造 `model` 角色的 `glm.FunctionCall` + `function` 角色的 `glm.Part(function_response=...)` + 一条 user 提示（`gemini/handlers.py:76-104`）。
- GenAI TOOLS（`reask_genai_tools`）：回放含 function_call 的 model `Content`，追加 user 角色 `Part.from_function_response(name, response={"error":...})`（`genai/handlers.py:81-89`）。
- VertexAI TOOLS：回放 `response.candidates[0].content` + `vertexai_function_response_parser` 生成的 function_response Content（`vertexai/handlers.py:92-121`）。

**模式 ③：模型完全没调工具时的纯 user 纠错兜底（本主题最关键的消息分支）**

几乎每个工具 handler 都为"零 tool call"准备了专用兜底，但**能否被执行取决于 parser 是否抛出可重试异常**：

- OpenAI `reask_tools`：`message.tool_calls` 为空时，不追加 tool 消息，改为追加 `{"role":"user","content":"Validation Error found... Recall the function correctly..."}`；无 choice 可回放时只追加该 user 消息（`openai/handlers.py:184-212`）。【桩验】2a 实证 attempt-2 消息角色为 `['user','assistant','user']`，纠错文案来自 `ResponseParsingError("No tool calls or function call found...")`。
- OpenAI Responses `reask_responses_tools`：响应无 `output`/无 tool 项时追加 user 纠错；对**空参数 `{}`** 有专门的强提示文案（"You MUST populate ALL required fields..."）；完全无 tool call 时同样兜底（`openai/handlers.py:237-295`；CHANGELOG #2498 记录该兜底）。
- Mistral TOOLS：零 tool_calls 时回放 assistant（若有 choice）+ 纯 user 纠错，不产生悬空 tool 角色消息（`mistral/handlers.py:331-347`；回归测试 `tests/v2/test_mistral_handlers.py:199-209` 断言 prose 无调用抛 `ResponseParsingError`）。
- Anthropic TOOLS：无 `tool_use_ids` 时追加 `{"role":"user","content":"Validation Error due to no tool invocation:\n..."}`（`anthropic/handlers.py:488-497`）。【桩验】4a 实证回放的 assistant block 类型为 `['text']`，随后是该专用 user 消息。
- Gemini TOOLS：无有效 function_call 时，若响应有文本则把文本作为 `{"role":"model","parts":[text]}` 回放，再追加 user 纠错（`gemini/handlers.py:63-74`；CHANGELOG 记录"blocked/empty/prose 而非 tool call"的保留反馈修复；`tests/test_genai_reask.py:71-84` 用真实 google-genai 类型单测了同名兜底函数）。
- GenAI TOOLS：`reask_genai_tools` 的 `function_call is None` 分支会回放 `model_content` 并追加 user 文本 Content（`genai/handlers.py:70-79`）——**但如第 4.4 节所述，parser 的裸 assert 使该 reask 在真实路径上不可达**。
- Bedrock TOOLS：无 toolUse 时追加 `{"role":"user","content":[{"text":"Validation Error due to no tool invocation..."}]}`（`bedrock/handlers.py:193-206`）。【桩验】6f 实证 reask 角色序列 `['user','assistant','user']`，末块键为 `['text']`。
- Writer TOOLS：追加的纠正文案特别强调"必须通过 tools_calls 调用函数，不要把工具名/参数写进 content"（`writer/handlers.py:57-69`）。
- xAI registry `reask_xai_tools`：把 `str(response)` 包成 assistant 消息再追加 user 纠错（`xai/handlers.py:111-134`）；但 `from_xai` 主模式不经过它。

**模式 ④：Cohere V1 的 `chat_history/message` 轮换**

V1 格式下首轮 `message` 是当前用户指令；失败重问时把当前 `message`（首轮是用户原文，后续轮是上一轮纠错）以 `{"role":"user","message":...}` 追加进 `chat_history`，再把 `kwargs["message"]` 设为新纠错文案（`cohere/handlers.py:205-212`）。

### 3.4 消息构造的两个完整性风险（代码可见）

- **reask 自身可能抛异常**：reask 假设响应具备特定结构（如 Anthropic JSON reask 直接 `for c in response.content`（`anthropic/handlers.py:676`）；Bedrock reask 直接 `response["output"]["message"]`（`bedrock/handlers.py:133,160`）；Vertex `vertexai_function_response_parser` 直接取 `response.candidates[0].content.parts[0].function_call.name`（`vertexai/handlers.py:97`））。若 parser 因某种异形响应抛了**可重试**错误、而 reask 处理同一响应时抛 `AttributeError/KeyError/TypeError`，该新异常不在重试元组内，循环在当前尝试终止（【桩验】中用缺少 `model_dump` 的 Anthropic 块复现了 `n_attempts=1, failed_attempts=1`、reask 抛 `AttributeError` 的形态；真实 SDK 对象通常具备这些属性，故主要是网关/桩/版本异形风险）。
- **xAI 的 `x_messages` 与 `messages` 双轨**：工厂 prepare 阶段一次性把 `messages` 转成 SDK chat 对象 `x_messages`（`xai/client.py:263,431`；handler 的 `handle_xai_tools` 也设置 `_xai_tool/x_messages`，`xai/handlers.py:151-169`，但工厂并未调用 registry request_handler）。主模式没有 reask；PARALLEL 分支的 `sample_parallel` 则每轮从 `retry_kwargs["messages"]` 重新转换（`xai/client.py:360-367,528-535`），所以并行路径的消息反馈是通的——但该路径的 parser 对零调用返回空迭代器（见 4.6）。

---

## 4. Provider × Mode 真实差异矩阵（核心）

### 4.1 总表（"模型不调工具 / 返回空"时的实际契约）

> "尝试数"列针对调用方传 `max_retries=N`（整数、所有失败均为该路径分类下的失败）：`N+1` = 契约重试满额；`1` = 只打一次。证据级别见各行。

| Provider（工厂/路由） | Mode（归一后） | 零工具调用 / 空结果时 parser 的行为 | 异常类型与可否重试 | 实际尝试数 | reask 反馈 | 证据 |
|---|---|---|---|---|---|---|
| OpenAI / Azure / Groq / Fireworks / Cerebras / Anyscale / Together / Databricks / DeepSeek / OpenRouter（TOOLS/MD/JSON/PARALLEL 共用 `openai/handlers.py`） | `TOOLS`（具体模型，强制 `tool_choice=function`） | 无 `tool_calls` 且无 `function_call` → 显式 raise；refusal → `raise AssertionError` | `ResponseParsingError`✅ / refusal 的 `AssertionError`❌ | 无调用 `N+1`；refusal `1` | 回放 assistant + 每 call 的 tool 消息；零调用纯 user 兜底 | 【代码】`openai/handlers.py:725-771`；【桩验】2a/2b |
| 同上 | `TOOLS` + `Iterable[Union[...]]`（经公开 wrapper） | wrapper 先把 alias 归一为 `IterableModel(Union)`，工具名变成 `IterableAOrB`，走单工具解析；零调用 → `ResponseParsingError` | ✅ | `N+1`（桩验 `N=2 → n=3`） | 同 TOOLS | 【桩验】wrapper 路由探针 |
| OpenAI | `JSON` / `JSON_SCHEMA` / `MD_JSON` | 空 content → `model_validate_json("")` / codeblock 提取后校验失败；无 choices → `ResponseParsingError`；`finish_reason=length` → `IncompleteOutputException` | `ValidationError/JSONDecodeError/ResponseParsingError`✅；Incomplete 直透 | `N+1`；截断 `1`（直透） | 回放 assistant + JSON 纠错 | 【代码】`787-813,1093-1124`；【桩验】2d；【测试】HTTP 矩阵 |
| OpenAI / Azure / OpenRouter / Cerebras 等（注册了 PARALLEL 的族） | `PARALLEL_TOOLS` | `not tool_calls` → 显式 `ResponseParsingError("No tool calls in response")` | ✅ | `N+1`（桩验 `N=1 → n=2`，wrapper 同样） | `reask_tools` | 【代码】`1172-1223`；【桩验】2c/5b；【测试】`test_parallel_tools_wrapper.py` |
| OpenAI / Azure | `RESPONSES_TOOLS` | 无 function_call：有 `output_text` 则校验文本（失败→ValidationError✅）；无 output_text 则回退 `_extract_tool_call_json`，Responses 对象无 `choices` → `ResponseParsingError("No choices")`✅；空 `{}` 参数仅 warning 后继续尝试校验 | ✅（多数分支） | `N+1` | 只追加 user 消息；空参数专用文案；零 output 项兜底 | 【代码】`1297-1364,229-298` |
| Anthropic（`from_anthropic` → `patch_v2`） | `TOOLS`（含旧 `ANTHROPIC_TOOLS/REASONING_TOOLS` 归一） | 收集 `tool_use` 块后用 `TypeAdapter(Annotated[list, Field(min_length=1,max_length=1)])` 校验：零块 → pydantic `ValidationError`；`stop_reason=max_tokens` → Incomplete | `ValidationError`✅ | `N+1`（忠实桩验 `N=1 → n=2`；wrapper `5c` 同） | 回放全部 blocks + 每个 tool_use 的 is_error tool_result；零调用专用 user 文案 | 【代码】`anthropic/handlers.py:520-549,435-500`；【桩验】4a/4b/5c；【测试】315 套件 |
| Anthropic | `PARALLEL_TOOLS`（旧 `ANTHROPIC_PARALLEL_TOOLS`） | `AnthropicParallelBase.from_response` 对零 `tool_use`（或无 content）**返回空生成器，不抛错** | 无异常 → 成功 | **1**（wrapper 桩验 `max_retries=2` 仍 `api_calls=1`，消费 `[]`） | 不可达 | 【代码】`anthropic/parallel.py:30-55`；【桩验】3c/5a/6i |
| Anthropic | `JSON`（旧 `ANTHROPIC_JSON`） | 无 text block → `ResponseParsingError`；max_tokens → Incomplete；strict 走 `model_validate_json`，非 strict 走 `json.loads` | ✅ | `N+1`（HTTP loopback 对 Anthropic JSON 有畸形恢复/耗尽用例，【测试】64 passed） | 仅追加引用旧文本的 user 纠错（不回放 assistant；角色交替待证） | 【代码】`628-755`；【测试】`test_retry_http_semantics.py` anthropic 参数 |
| Anthropic | `JSON_SCHEMA`（原生 structured outputs；旧 SDK 降级 JSON handler） | 无 text → `ResponseParsingError`；非 Message → ResponseParsingError；max_tokens → Incomplete | ✅ | `N+1` | 同 JSON | 【代码】`759-936` |
| Google GenAI（`google.genai`，`from_genai` → `patch_v2`） | `TOOLS`（`tool_config=ANY` + `allowed_function_names` 强制单工具） | `parse_genai_tools` 用**裸 `assert`** 校验候选数/部件数/`function_call is not None`/工具名；文本-only 响应触发 `AssertionError("Please return your response as a function call")` | `AssertionError`❌（`python -O` 后变为 `AttributeError` 等） | **1**（忠实 stub 桩验 `N=2 → IRE n=1, calls=1, failed=0, cause=AssertionError`） | `reask_genai_tools` 有零调用兜底但**不可达** | 【代码】`genai/handlers.py:144-169,28-89,475-486`；【桩验】6c；live 测试只覆盖"有 call 但 validator 失败→n=3"（`tests/llm/test_genai/test_reask.py`） |
| Google GenAI | `JSON`（`response_mime_type=application/json` + `response_schema`） | `model_validate_json(completion.text)`；空文本 → ValidationError✅；blocked/无候选时 SDK `.text` 行为未在本环境验证 | 空文本✅；SDK 抛 ValueError 时❌ | 空文本 `N+1`；其余【待证】 | 回放 candidate content + user 纠错 | 【代码】`130-141,92-116,553-565` |
| Gemini 旧 SDK（`google.generativeai`，`from_gemini`） | `TOOLS`（旧 `GEMINI_TOOLS`） | 结构缺失被 catch 成 `ResponseParsingError("No tool call found...")`；args 缺失 → ResponseParsingError | ✅ | `N+1`（parser 桩验 6e） | 零调用回放 model 文本 + user 纠错；有 call 走 function/function_response 三件套 | 【代码】`gemini/handlers.py:156-188,46-105`；【桩验】6e；wrapper prepare 需旧 SDK，本环境缺失【待证】 |
| Gemini 旧 SDK | `MD_JSON`（旧 `GEMINI_JSON` 归一） | `_response_text` 吞掉 blocked/empty 的 `ValueError` 返回 None → `ResponseParsingError` | ✅ | `N+1` | `reask_gemini_json` 引用文本或占位符 | 【代码】`38-43,127-153,108-124` |
| VertexAI（`from_vertexai` → `patch_v2`） | `TOOLS` | `parse_vertexai_tools` 直接链式 `candidates[0].content.parts[0].function_call.args`：文本-only/空候选 → `AttributeError/IndexError` | ❌（非元组） | **1**（parser 桩验 6g；wrapper prepare 需 vertexai SDK，本环境缺失） | reask 同样假设 function_call 存在，不可靠 | 【代码】`vertexai/handlers.py:147-159,92-106`；【桩验】6g；【待证】wrapper 全链路 |
| VertexAI | `MD_JSON`（旧 `VERTEXAI_JSON`） | `model_validate_json(completion.text)`；空 → ValidationError✅ | ✅ | `N+1` | 回放 candidate content + user（引用 `response.text`） | 【代码】`162-173,124-144` |
| VertexAI | `PARALLEL_TOOLS`（旧 `VERTEXAI_PARALLEL_TOOLS`） | `VertexAIParallelBase.from_response` 零 function_call → **空生成器**；无 candidates → 空生成器 | 无异常 → 成功 | **1**（parser 桩验 6h） | 不可达 | 【代码】`vertexai/parallel.py:26-53`；注意 handler 仅当 `response_model` 是 `ParallelBase` 实例才走该分支，wrapper 传原始 alias 时的分派【待证】（`handlers.py:488-497`） |
| Cohere（`from_cohere` → `patch_v2`） | `TOOLS`（实为 prompt-JSON；V1 原生 `tool_calls` 优先） | 无 tool_calls 时取文本：`response.text` 为空串则 `extract_json_from_codeblock("")` 返回 `""` → `ValidationError`；无 text/message 结构 → `ResponseParsingError` | ✅ | `N+1`（wrapper 桩验空文本 `N=1 → n=2`） | V2 追加 user 纠错；V1 轮换 chat_history/message | 【代码】`cohere/handlers.py:99-117,270-331,193-214`；【桩验】wrapper 探针 |
| Cohere | `JSON_SCHEMA` / `MD_JSON` | 文本 JSON 校验失败 → ValidationError/ResponseParsingError | ✅ | `N+1` | 同基类 reask | 【代码】`335-470` |
| Mistral（`from_mistral` → `patch_v2`） | `TOOLS`（`tool_choice="any"` 强制） | 零 tool_calls → 显式 `ResponseParsingError("No tool calls found in Mistral response")` | ✅ | `N+1`（桩验 6b + wrapper 探针 `n=2`；专属测试 `test_mistral_handlers.py:199`） | 回放 assistant + 零调用纯 user + 每 call tool 消息 | 【代码】`mistral/handlers.py:237-258,321-363`；【桩验】6b |
| Mistral | `TOOLS` + `Iterable[Union]`（handler 内并行分支） | handler 直调时零 calls → `return iter(results)` 空迭代器（静默）；**但公开 wrapper 先经 `prepare_response_model` 把 alias 归一为 `IterableModel`（工具名 `IterableAOrB`），改走单工具解析并抛 ResponseParsingError** | 直调静默 C；公开路径 ✅ | 直调 `1`；公开 `N+1`（wrapper 桩验 `N=2 → n=3`） | 公开路径走标准 reask | 【代码】`mistral/handlers.py:391-413` vs `response_model.py:174-184,197-200`；【桩验】6a 与 wrapper 探针对照 |
| Mistral | `JSON_SCHEMA` / `MD_JSON` | 文本校验失败 → ValidationError；length → Incomplete | ✅ | `N+1` | 回放 assistant content + user 纠错 | 【代码】`426-660` |
| Bedrock（`from_bedrock` → `patch_v2`，Converse dict） | `TOOLS` / `TOOLS_STRICT` | 无 `toolUse` block → `ResponseParsingError("No tool use found...")`；工具名不符 → ResponseParsingError；非 dict → ResponseParsingError；`stopReason=max_tokens` → Incomplete；`stream=True` → ConfigurationError（不发请求） | ✅（Incomplete/Config 除外） | `N+1`（parser 桩验 6f） | 回放 message dict + 单个 toolResult error 或 no-invocation text | 【代码】`bedrock/handlers.py:563-646,151-209`；【桩验】6f |
| Bedrock | `JSON_SCHEMA` / `MD_JSON` | 无 text block → ResponseParsingError；JSON 校验失败 → ✅ | ✅ | `N+1` | `reask_bedrock_json` | 【代码】`542-560,669-770` |
| Writer（`from_writer` → `patch_v2`） | `TOOLS`（`tool_choice="auto"`，非强制） | 无 choices → ResponseParsingError；无 tool_calls → ResponseParsingError；length → Incomplete | ✅ | `N+1`（wrapper 桩验 `N=1 → n=2`） | 回放助手消息 + 强工具格式纠正 | 【代码】`writer/handlers.py:167-212,49-71`；【桩验】wrapper 探针 |
| Writer | `JSON_SCHEMA` / `MD_JSON` | 文本校验失败 → ValidationError；`response_format=json_schema`（Writer 原生）/ codeblock 提取 | ✅ | `N+1` | `reask_writer_json` | 【代码】`216-360,74-93` |
| xAI（`from_xai` / `from_provider("xai/...")`，**自研工厂**） | `TOOLS` | 闭包内 `chat.sample()` 后：有 tool_calls 走 `_validate_model_from_json`；无 calls 但有文本则尝试 JSON 提取；两者都无 → **裸 `ValueError`**；参数校验失败抛 pydantic `ValidationError` | ❌ 均不在统一元组（且无循环） | **1**（工厂桩验 `max_retries=3`：`creates=1,samples=1`，ValueError 原样） | 无（registry reask 不被工厂调用） | 【代码】`xai/client.py:459-517`；【桩验】xAI 工厂 E2E |
| xAI | `JSON_SCHEMA` | `chat.parse(response_model)` 由 SDK 完成结构化解析，失败抛 `ValidationError` 等 | 无循环 | **1**（工厂桩验坏模型 → 裸 ValidationError，`parses=1`） | 无 | 【代码】`xai/client.py:439-458`；【桩验】 |
| xAI | `MD_JSON` | 单次 sample + codeblock/JSON 校验；无文本 → 裸 `ValueError` | ❌ | **1** | 无 | 【代码】`xai/client.py:548-571` |
| xAI | `PARALLEL_TOOLS` | 工厂内自建 `retry_sync_v2` + `sample_parallel`；registry `XAIParallelToolsHandler` 零 calls → `return iter(results)` 空迭代器 | 无异常 → 成功 | **1 次 sample**（工厂桩验 `max_retries=2`：`samples=1`，消费 `[]`） | reask 每轮重转 messages，但空结果不触发 | 【代码】`xai/client.py:518-547`、`xai/handlers.py:488-525`；【桩验】 |
| 经通用 `instructor.patch(..., provider=XAI, mode=...)` 而非 `from_xai` | 全部注册模式 | 走统一循环 + registry handler：TOOLS 空 → 裸 ValueError（❌ 1 次，桩验 6d `IRE n=1 cause=ValueError`）；PARALLEL 空 → 空迭代器（C）；JSON 两 handler 裸 ValueError（`xai/handlers.py:614,717`） | 混合 | 见各行 | registry reask | 【代码】`xai/handlers.py:345-717`；【桩验】6d |
| LiteLLM（`from_litellm`） | 透传 `patch_v2(provider=Provider.OPENAI, mode=...)` | 同 OpenAI 族 | ✅ 为主 | `N+1` | 同 OpenAI | 【代码】`v2/providers/litellm/client.py:56` |

### 4.2 差异的本质归纳

1. **"空"的翻译方式不统一**：成熟路径把"没有预期载荷"显式翻译成 `ResponseParsingError`（OpenAI、Mistral、Writer、Gemini、Bedrock、Cohere 的多数分支）或借助 pydantic 列表约束翻译成 `ValidationError`（Anthropic TOOLS 的 `min_length=1`）；另一些路径保留了 v1 风格的 `assert`/裸 `ValueError`/链式索引（GenAI、xAI、Vertex 单工具），而重试谓词只认 4 类异常，于是这些"解析失败"绕过了重试预算。
2. **并行模式存在"空即成功"的语义漏洞**：OpenAI 并行 parser 在零调用时抛错（重试），而 Anthropic/Vertex/xAI 的并行 `from_response` 把零结果建模为"返回空迭代器"。由于重试循环只在**抛异常**时计数，空迭代器被 `_finalize_parsed_response` 原样返回（`retry.py:84-108` 只特殊处理 `IterableBase`/`AdapterBase`/`list`/`ListResponse`/`BaseModel`，裸 generator/iterator 直接透传），形成"上限形同虚设"的静默路径。CHANGELOG（`CHANGELOG.md:101,114`）记录的并行加固（#2675/#2698）解决的是**未知工具名**和**已有调用的校验边界**，明确写了"live provider compatibility is not established by offline tests"，但**零调用空迭代器**这一情形在本树代码中仍然存在。
3. **工厂接线不一致**：除 xAI 外所有 provider 工厂都收敛到 `patch_v2 → retry_*_v2`（grep 全树仅 `patch.py` 与 `xai/client.py` 调用 retry 循环）；xAI 保留了一套内联单次执行 + 仅并行分支接重试的旧结构，导致 `max_retries` 在其主模式上是死参数。
4. **协议消息构造的正确度分层**：工具类路径普遍维护了"assistant 工具调用 ↔ tool/tool_result"的配对（Anthropic 还修了多 id 配对）；JSON 类路径多数回放 assistant 消息，但 Anthropic JSON 只追加 user 纠错；GenAI 的 no-call reask 写好了却被异常分类阻断。
5. **wrapper 的模型归一化会改变 handler 可见的类型**：`prepare_response_model` 把裸 `Iterable[Union[...]]` 改写为 `IterableModel`（`response_model.py:174-184`），因此 handler 中针对 raw alias 的并行分支（Mistral `handlers.py:391-413` 等）在公开 `patch_v2` 路径上通常不可达；真正的并行公开入口是 `Mode.PARALLEL_TOOLS`（属于 `Mode.parallel_modes()`，wrapper 跳过 prepare，`patch.py:284`），这也是为什么 Anthropic/OpenAI/xAI 的 PARALLEL 行为才是用户实际会遇到的契约。

---

## 5. 重试计数、失败记录与可观测性契约

- **`InstructorRetryException.n_attempts`** = 循环记录的 `last_attempt_number`（tenacity `attempt.retry_state.attempt_number`，1 基），即 Instructor 尝试数；非 retryable 异常在第 1 次终止时也是 1（`retry.py:229-230,392`）。HTTP 测试逐案断言该值与 `completion:kwargs` 事件数一致（`test_retry_http_semantics.py:232-236`）。
- **`failed_attempts: list[FailedAttempt]`** 只在捕获 `_RETRYABLE_PARSE_ERRORS` 时追加（`FailedAttempt(attempt_number, exception, completion=response)`，`errors.py:130-160`；`retry.py:320-326`）。因此：
  - 路径 B（AssertionError/ValueError/AttributeError）耗尽/终止时 `failed_attempts == []`，`last_completion=None`，但 `__cause__` 保留原始异常；
  - 路径 A 耗尽时条数 = 尝试数（`test_retry_json_mode.py:58-59`）；
  - API 错误不进入 `failed_attempts`（HTTP 矩阵中 `error_type` 为 SDK 异常时断言 `completion:error == 1`）。
- **钩子事件契约**（`instructor/v2/core/hooks.py`；发射点在 retry.py）：
  - `completion:kwargs`：每次 Instructor 尝试发射一次（含最终重试的 kwargs）；
  - `completion:response`：每次拿到响应后发射（usage 兼容时还发 `completion:usage`）；
  - `completion:error`：仅 `func` 抛 API 异常时发射，metadata 含 `attempt_number/max_attempts/is_last_attempt`；
  - `parse:error`：仅 retryable 解析失败时发射，`is_last_attempt = (max_attempts == attempt_number or budget_error is not None)`（`retry.py:340-348`）；
  - `completion:last_attempt`：外层兜底时发射（含 IRE/预算/不可重试异常）；取消不发任何错误钩子（HTTP 测试 `test_async_cancellation_does_not_retry`）。
  - 自定义 tenacity 策略下 `max_attempts=None`，`completion:error` 的 `is_last_attempt=False` 不代表终态，终态以 `completion:last_attempt` 为准（CHANGELOG #2625；`docs/concepts/retrying.md:40-44`；HTTP 测试 `test_custom_policy...` 断言）。
- **usage 累计**：循环用 `_initialize_usage(provider)` 建 OpenAI 形态或 Anthropic 形态的累计器，每轮 `update_total_usage`；只有所有响应 usage 都兼容时才把累计快照挂到成功模型 `_total_usage` / IRE `total_usage`（`retry.py:223-272`、`errors`/`usage.py`）。`token_budget` 在**每次解析失败后、构造下一轮 reask 前**检查；触顶抛 `TokenBudgetExceeded`（携带累计 usage），usage 不可核算时抛 `TokenUsageUnavailableError` 而不是再发请求（`core/budget.py`；`docs/concepts/retrying.md:102-143`；`tests/v2/test_retry_budget.py` 所属 485 行套件【测试】通过）。
- **异常可pickle/兼容**：`InstructorError.__reduce__` 用 `_restore_instructor_error` 保留关键字参数与 `__dict__`（`errors.py:84-127`），`tests/v2/test_error_pickling.py` 覆盖。

---

## 6. 本次分析的验证方法与已执行证据

1. **静态阅读**：`instructor/v2/core/`（retry、patch、client、registry、messages、mode、errors、usage、streaming、response_model、json、handler、decorators、provider_specs）与 `instructor/v2/providers/{openai,anthropic,genai,gemini,vertexai,cohere,mistral,bedrock,writer,xai,perplexity,openrouter,azure,openrouter,litellm}/` 全部 handler/client，以及 `instructor/__init__.py`、`instructor/auto_client.py`（shim）、`docs/concepts/retrying.md`、`CHANGELOG.md`、相关测试。
2. **桩验（真实代码执行，脚本经 stdin 运行、未落盘、未改仓库）**：在仓库 `.venv`（`uv run python -P`）中直接调用 `retry_sync_v2` 与 `patch_v2`，用 `types.SimpleNamespace`/最小 SDK stub 构造各 provider 的响应形状。关键结果已嵌入第 2.3、4.1 节，汇总：
   - 循环分类矩阵 10 个场景（第 2.3 节）全部符合代码推断；
   - OpenAI TOOLS 无调用→重试→成功（消息 `user/assistant/user`）、refusal→1 次 AssertionError、PARALLEL/JSON 空→满额重试；
   - Anthropic TOOLS 无调用→`ValidationError` 满额重试且 reask 形状正确；Anthropic PARALLEL wrapper 级 `max_retries=2` 仍 1 次调用返回空 generator；
   - GenAI TOOLS 忠实 stub 下无 call → `AssertionError` → `n=1, failed=0`；
   - Mistral 单 TOOLS / Writer / Cohere 空 → 满额重试；Mistral raw-alias 并行分支直调静默空、但 wrapper 归一后改为可重试；
   - Gemini/Bedrock 无调用 → `ResponseParsingError`；Vertex 单 TOOLS → `AttributeError`、Vertex 并行 → 空生成器；
   - xAI 工厂用 stub `xai_sdk` 端到端验证：主模式 `max_retries=3` 空响应 1 次 sample 裸 `ValueError`、JSON_SCHEMA 坏输出裸 `ValidationError`、PARALLEL 空结果 1 次 sample 返回空迭代器、正常工具调用成功。
3. **仓库测试实跑（`uv run --extra dev`，pytest 9.2 / pytest-asyncio 1.4）**：
   - `tests/core/test_retry_json_mode.py` + `tests/v2/test_retry_runtime.py` + `tests/v2/test_retry_isolation_contract.py` → **31 passed**；
   - `tests/core/test_retry_http_semantics.py` → **64 passed**（loopback HTTP + 真实 openai/anthropic SDK；参数计数与 OpenAI×sync/async + Anthropic×sync/async 全量相符）；
   - `tests/v2/test_anthropic_handlers.py` + `test_mistral_handlers.py` + `test_retry_budget.py` + `test_handler_registration_unified.py` → **315 passed, 1 skipped**。
   - 工作树在分析前后 `git status` 均无跟踪文件改动（仅 uv 创建/更新了被 gitignore 的 `.venv`）；本文件是唯一新增交付物。
4. **未运行**：`tests/llm/` 下需要真实 provider 密钥的集成/eval 测试（本环境无 `OPENAI_API_KEY`/`ANTHROPIC_API_KEY` 等）；未安装的 SDK（google-genai、google-generativeai、cohere、mistralai、boto3、google-cloud-aiplatform、writerai、xai-sdk、groq、cerebras）对应的 wrapper 全链路用例以 handler 直调 + 代码推断替代。

---

## 7. 仍需补证的范围（建议的验证实验）

以下结论由代码 + 桩支持，但**未经真实 provider / 真实 SDK / 真实 HTTP 协议**证实，建议按优先级补证：

1. **【高】真实 provider 的"零工具调用/空输出"计数矩阵**。在有密钥的 CI 中，对每个 provider×mode 用两种方式注入异常响应：(a) 录制/代理层返回"纯文本无 tool_call / 空 content / 空 candidates"；(b) 直接用 loopback 服务器返回各 provider 原生 JSON 形状（参照 `tests/core/test_retry_http_semantics.py` 的 Endpoint 模式扩展到 GenAI/Gemini/Vertex/Cohere/Mistral/Bedrock/Writer/xAI）。断言实际 HTTP 请求数：路径 A 应为 `N+1`，路径 B/C 应为 `1`。这能把第 4.1 表中所有【桩验】/【代码】行升级为实证，并暴露网关对 `tool_choice` 强制的真实遵从度（OpenAI 兼容族注释多处提到"不 honor forced tool_choice 的兼容 provider"）。
2. **【高】Anthropic JSON/JSON_SCHEMA reask 的协议接受度**。该 reask 不回放 assistant 消息、连续追加 user 轮（`anthropic/handlers.py:681-688`）。需用真实 Anthropic API 验证第二轮是否被 400（角色交替/消息序列）拒绝；loopback 测试只校验消息增长。若被拒，应改为"回放 assistant 文本 + user 纠错"（与 OpenAI/Vertex 对齐）。
3. **【高】GenAI TOOLS 裸 assert 的真实异常与可达性**。用安装 `google-genai` 的环境 + 真实 `GenerateContentResponse`（文本-only candidate）确认 `parse_genai_tools` 抛出的是 `AssertionError`（而非 SDK 在构造响应时已抛异常），并验证 `from_genai` wrapper prepare（`types.GenerateContentConfig`/schema 映射）在当前 SDK 版本下正常；随后评估把三处 `assert`（`genai/handlers.py:153,159,163-164`）改为 `ResponseParsingError`，使已存在的 `reask_genai_tools` 零调用分支真正生效。`tests/llm/test_genai/test_reask.py` 目前只覆盖"有 function call 但字段 validator 失败 → `n_attempts=3`"。
4. **【中】VertexAI 两条路径的 wrapper 全链路**。安装 `google-cloud-aiplatform`（或新 `google-genai` vertex 模式）后验证：单模型 TOOLS 文本-only 是否确实以 `AttributeError` 终止于 1 次；`VertexAIParallelToolsHandler.parse_response` 中 `isinstance(response_model, ParallelBase)` 分支在 `patch_v2` 传原始 alias（parallel 模式跳过 prepare）时是否命中——若不命中会落到 `parse_vertexai_tools` 单调用解析（`vertexai/handlers.py:488-497`），需要 wrapper/handler 的模型传递对齐测试。
5. **【中】xAI 工厂无重试是否为有意契约**。需向维护者确认 `from_xai` 主模式忽略 `max_retries` 是设计（依赖 xai-sdk 自身重试 + 用户外层 tenacity）还是遗漏；若是遗漏，应对齐 `patch_v2` 或在闭包内接入 `retry_*_v2`（PARALLEL 分支已有范例）。同时核实真实 `xai_sdk` 的 `chat.sample()/chat.parse()` 自带传输重试次数与异常类型。
6. **【中】各 SDK 自身传输重试默认值**。文档仅明确 OpenAI/Anthropic 默认 2 次（`docs/concepts/retrying.md:46-50`）；GenAI、Gemini、Vertex、Cohere、Mistral、Bedrock(botocore)、Writer、xAI、Groq、Cerebras SDK 的默认重试/超时策略未逐一按已安装版本核证；两层计数叠加的实际上界需要这些数字。
7. **【中】流式重试的端到端计数**。为 `Partial`/`Iterable` 流式路径补"首轮流即空/JSON 半截"的真实或 loopback 测试，明确 sync 首块预取（`retry.py:285-301`）与 async 无预取（`retry.py:596-614`）的行为差，以及调用方延迟消费时校验异常是否还能触发重试（预期不能——循环已返回流）。
8. **【低】reask 对异形响应的健壮性**。为各 reask handler 增加"parser 抛 retryable 错误但响应缺 reask 假设字段"的用例（如 Anthropic JSON 响应无 `content`、Bedrock 响应非 dict、Vertex 无 candidates），确认二次异常不会以 `failed_attempts=1/n=1` 的迷惑形态终止；可考虑在循环内对 reask 异常做分类兜底。
9. **【低】Bedrock 多 toolUse 的 toolResult 配对**。`reask_bedrock_tools` 只取第一个 toolUseId（`bedrock/handlers.py:163-168`）；当前 Bedrock 未开放 PARALLEL_TOOLS，单模型无影响，若未来支持多工具需按 Anthropic 的全 id 模式修复。
10. **【低】数字 `timeout` 与非 OpenAI 客户端的转发语义**。`timeout` 留在 kwargs 中会传给各 provider SDK 的 create 调用，不同 SDK 的 timeout 参数形态（秒数 vs `httpx.Timeout` vs botocore config）需逐一确认不会被 provider prepare/cleanup 误删或误传。

---

## 8. 对调用方的含义与规避建议（基于契约现状，不含代码改动）

- **不要假设 `max_retries` 跨 provider/模式等价**：它只对"被翻译成 4 类可重试异常的解析失败"保证 `N+1` 次尝试。评估可靠性时应按第 4.1 表逐路径确认；对"模型不调工具"这一具体失败模式，OpenAI 族、Anthropic TOOLS、Mistral/Writer/Cohere/Bedrock/Gemini 单工具/JSON 路径有重试与纠错消息，而 **GenAI TOOLS、Vertex TOOLS、xAI 主模式**没有，**Anthropic/Vertex/xAI 的 PARALLEL_TOOLS 空结果**会静默返回空集合。
- **需要统一强保证时用自定义 tenacity 策略**（文档 `docs/concepts/retrying.md:180-222` 已有范例）：传入 `Retrying(retry=retry_if_exception_type((ValidationError, ResponseParsingError, AssertionError, ValueError, AttributeError, IndexError, ...)), stop=stop_after_attempt(N+1))` 可覆盖路径 B 的异常分类；但**路径 C（空迭代器不抛错）无法用异常策略补救**，只能在拿到结果后判空并在外层自行重开一次提取（新的 `client.create` 调用拥有独立预算），或等待解析器把零调用改为 `ResponseParsingError`（即第 7 节建议 1/3 的修复方向）。
- **区分异常类型处理**：`except IncompleteOutputException` 应单独捕获并加大 `max_tokens`/简化 schema（它不会被 Instructor 重试，#2273 行为）；`except InstructorRetryException as e` 时检查 `e.failed_attempts`（空列表意味着终止于非解析异常或 reask 二次异常，应看 `e.__cause__`）与 `e.n_attempts`；`TokenBudgetExceeded` 是成本控制信号而非解析失败。
- **入口选择影响默认预算**：用 `instructor.from_*()` 的 `client.create(...)` 默认 `max_retries=3`；直接用 `instructor.patch(client)` 后的底层 create 或 `retry_sync(...)` 默认 `1`，迁移代码时需显式传参。
- **排查"为什么只发了一次请求"** 的决策顺序：① 该 provider/模式是否走 `patch_v2` 统一循环（xAI 主模式否）；② 失败信号类型是否在 `_RETRYABLE_PARSE_ERRORS`；③ parser 是否其实返回了空集合（路径 C，查返回值而非异常）；④ 是否 `IncompleteOutputException`/预算/取消/SDK 错误的直透分支；⑤ 是否 reask 构造抛了二次异常；⑥ SDK 自身重试与 Instructor 计数不要相加报告。

---

## 附录 A：关键代码索引

| 主题 | 位置 |
|---|---|
| 可重试异常元组 / 计数公式 / 同步循环 | `instructor/v2/core/retry.py:59-68,151-409` |
| 异步循环（与同步同构，无 Partial 预取） | `instructor/v2/core/retry.py:472-713` |
| 兼容 `retry_sync/retry_async`（默认 1） | `instructor/v2/core/retry.py:412-469` |
| 补丁包装器（request_handler 一次、接入循环、默认 1） | `instructor/v2/core/patch.py:234-361`（sync）、`364-491`（async） |
| 高级 `Instructor.create`（默认 3）/ partial/iterable | `instructor/v2/core/client.py:507-702` |
| 消息隔离/提取/dump/合并 | `instructor/v2/core/messages.py:47-104` |
| 模式注册表与懒加载 | `instructor/v2/core/registry.py:37-43,162-213,383-398` |
| Provider→handler 模块/模式能力单一事实源 | `instructor/v2/core/provider_specs.py:114-538` |
| 异常层级 | `instructor/v2/core/errors.py:22-213,285-360,504-620` |
| 流式路由判定 | `instructor/v2/core/streaming.py:18-65` |
| 模型归一化（Iterable alias → IterableModel） | `instructor/v2/core/response_model.py:132-204` |
| OpenAI 全部模式 handler + 4 个 reask | `instructor/v2/providers/openai/handlers.py:104-375,495-1364` |
| Anthropic 工具/并行/JSON/结构化输出 + reask | `instructor/v2/providers/anthropic/handlers.py:181-936`；`anthropic/parallel.py:30-55` |
| GenAI 工具断言与 reask | `instructor/v2/providers/genai/handlers.py:28-169,349-577` |
| Gemini 旧 SDK parser/reask | `instructor/v2/providers/gemini/handlers.py:38-378` |
| VertexAI parser/reask/并行 | `instructor/v2/providers/vertexai/handlers.py:92-121,147-173,353-497`；`vertexai/parallel.py:26-53` |
| Cohere 文本提取/reask/三模式 | `instructor/v2/providers/cohere/handlers.py:99-214,218-470` |
| Mistral 无调用分类与并行内联分支 | `instructor/v2/providers/mistral/handlers.py:237-267,321-422` |
| Bedrock 提取/reask/四模式 | `instructor/v2/providers/bedrock/handlers.py:125-209,542-770` |
| Writer 工具/JSON 分类与 reask | `instructor/v2/providers/writer/handlers.py:33-360` |
| xAI 自研工厂（主模式无循环）与 registry handler | `instructor/v2/providers/xai/client.py:238-588`；`xai/handlers.py:91-134,345-717` |
| Perplexity / OpenRouter 薄 handler | `instructor/v2/providers/perplexity/handlers.py`、`instructor/v2/providers/openrouter/handlers.py` |
| xAI 的 `from_provider` 落点 | `instructor/v2/auto_client.py:1296-1341` |
| 计数契约测试 | `tests/core/test_retry_json_mode.py`、`tests/core/test_retry_http_semantics.py`、`tests/v2/test_retry_runtime.py`、`tests/v2/test_retry_isolation_contract.py`、`tests/v2/test_retry_budget.py` |
| 各 provider handler 单测 | `tests/v2/test_{anthropic,mistral,cohere,bedrock,openai_compat,genai_handlers_deterministic}_handlers.py` 等 |
| 真实 API 重试测试（需密钥，本次未运行） | `tests/llm/test_core_providers/test_retries.py`、`tests/llm/test_genai/test_reask.py` |
| 官方重试文档 | `docs/concepts/retrying.md` |

---

*本文件是分析结论与契约说明，不包含代码修改；所有【桩验】均在不改动仓库源码的前提下以临时进程执行。*
