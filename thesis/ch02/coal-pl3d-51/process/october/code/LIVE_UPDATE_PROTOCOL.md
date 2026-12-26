# 离线结果页更新协议

当前页面只对应Q=0.03m³/s的共享二维非均质场主批，默认查看实际注液120s并通过数值校验的终态。历史排量单独归档。

## 发布顺序

1. 后台更新summary.json，并完成本轮需要替换的PNG/SVG/GIF。
2. summary.metadata写入`live_revision`、`live_updates_active`、`live_updated_utc`。调用build_site.py后，HTML先写同目录临时文件，再原子replace为index.html。
3. 最后原子发布live_revision.js：

```js
window.__coalLiveRevision && window.__coalLiveRevision({
  revision: "opaque-content-revision",
  active: true,
  updated_utc: "2026-10-27T13:44:09+00:00",
  counts: {completed: 0, partial: 12, failed: 0, pending: 39}
});
```

`revision`是不透明字符串。页面固定每10秒加载一次本目录classic script `live_revision.js?nocache=Date.now()`；不使用fetch/XHR，不访问网络服务。

## 页面行为

- 相同revision：只更新页面的信号时间/运行状态，不重载HTML或替换全场数据。
- 不同revision：保存当前case_id、hash、进度开关、搜索条件、筛选条件及滚动位置，然后以`index.html?live=<revision>`重载最新HTML。状态优先存sessionStorage，file环境不可用时降级到window.name。
- `active=false`且revision更新：仍先完成最后一次重载；新页面停止轮询。
- 仅`active=false`停止轮询。即使51个PDE均已完成，只要active仍true，仍继续等待GIF、综合图等后续文件发布。
- 页面恢复默认“120s终态”原则，除非用户此前明确开启进度查看；该选择在自动重载后保留。

所有已存在PNG/SVG/GIF的图像与打开链接加`?v=<mtime_ns>-<size>`，避免覆盖同名文件后显示旧缓存。未生成的可选GIF/综合图不产生链接。

## 标量进度与图片时刻

- `last_accepted_time_s`：history当前接受分支的最新有效标量推进时刻；正式主批为种子后注液时长。
- `solver_last_accepted_time_s`：对应原求解器时刻。
- `last_time_s`：最新完整NPZ/图片对应的注液时长。
- `solver_time_s`：该图片对应的原求解器时刻。

进度视图明确分列“当前推进X秒；图片对应最近保存Y秒”。几何、开度、压力和已保存状态注入量始终对应完整NPZ，不能用history标量冒充新全场图。中间快照与未完成工况仅在主动开启进度后显示。
