# Third-party licenses

## ComfyUI-KJNodes and ComfyUI-VideoHelperSuite

The animated latent-preview implementation in `nodes/ltx/preview.py` and
`system/live_preview.py` includes logic adapted from
[ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) by Kijai and
[ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)
by Kosinkadink. Both upstream projects are licensed under the GNU General
Public License, Version 3. The adapted code was modified by Maxed Out in 2026
for automatic LTX 2.3 fallback decoding, private preview events, persistent
preview output, and integration with ComfyUI-MaxedOut.

ComfyUI-MaxedOut is distributed under the GNU General Public License, Version
3. The complete license text is included in the repository-root `LICENSE`.

## ComfyUI-Krea2Edit

`nodes/krea2_edit_core.py` is adapted from
[ComfyUI-Krea2Edit](https://github.com/lbouaraba/comfyui-krea2edit) by Conrad
Locke, revision `86f886dac23013d88996e3a2e99093ba44d322fb`. It was modified to
extract only the implementation used by the Maxed Out nodes. The upstream
project is licensed under the Apache License, Version 2.0.

V2 reference placement and reference pre-encoding were adapted from revision
`13ef60f20828949becada815d3cbc371eb5ccaab`, retaining the MXD per-image controls
and latent output.

The complete license text is included at
`third_party/ComfyUI-Krea2Edit/LICENSE`.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

<http://www.apache.org/licenses/LICENSE-2.0>

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

## Set/Get frontend nodes

`web/nodes/mxd_set_get.js` adapts `web/js/setgetnodes.js` from
[ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes), licensed under
GPL-3.0 (full text in the repository-root `LICENSE`). Upstream credits
[diffus3's SetGet](https://github.com/diffus3/ComfyUI-extensions) as its origin.
The installed source snapshot used on 2026-11-08 has SHA-256
`82d4dbcf522c23679e28132a59d907a33bc4c580e1c787afa713e3cae1e0c59d`.

MXD adds provider detection and a singleton guard, places fallback nodes in
MXD/Utilities, updates package metadata, and makes the add-node commands
independent of KJ's other modules. KJ's enabled Set/Get script takes precedence;
the fallback does not register nodes, settings, menus or hooks alongside it.
The original SetNode/GetNode keys and KJ settings IDs are retained for compatibility.

## Label frontend node

`web/nodes/mxd_label.js` adapts the canvas layout and styling behavior of
[rgthree-comfy's Label](https://github.com/rgthree/rgthree-comfy/blob/main/src_web/comfyui/label.ts)
and retains its workflow key and properties. Maxed Out adds fallback
registration and subdued colors for missing-node placeholders.

MIT License

Copyright (c) 2023 Regis Gaughan, III (rgthree)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
