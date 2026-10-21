# Three.js 本地依赖

- 固定版本：`three@0.180.0`（MIT）。
- 来源：`https://registry.npmjs.org/three/-/three-0.180.0.tgz`。
- 保留 `build/three.module.js`、`build/three.core.js`、`examples/jsm/controls/OrbitControls.js` 和原始 `LICENSE`。
- 唯一源码调整：`OrbitControls.js` 中 `from 'three'` 改为 `from './three.module.js'`，便于同源离线加载。
- 不在运行时访问 CDN。模块随 Python 包发布，由受限静态资源路由提供。
