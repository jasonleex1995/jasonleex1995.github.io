# Projects

각 프로젝트는 **자기만의 독립된 페이지**를 가집니다 (예: `projects/dot-qr/index.html`).
`projects.html`(인덱스)는 `data/projects.json`을 읽어 카드 목록을 만들고, 각 카드는 해당 프로젝트 페이지로 연결됩니다.

## 새 프로젝트 추가하기

### 1. 프로젝트 페이지 만들기
`_template/`을 복사해서 슬러그 이름의 폴더로:

```bash
cp -r projects/_template projects/my-project
```

그 안의 `index.html`을 채우세요 (제목, 저자, 학회, 링크, teaser 이미지, abstract, BibTeX).
- teaser 이미지 등 자료는 그 폴더 안에 두고 상대경로로 참조 (`teaser.webp`)
- 사진은 웹용으로 압축 권장 (폭 1600px WebP) — `assets/photos/README.md`의 변환법 참고
- 완전히 다른 디자인(예: Nerfies 템플릿)을 쓰고 싶으면, 그 폴더의 `index.html`을 통째로 교체해도 됩니다. 인덱스는 URL만 알면 되니까요.

> 페이지 주소는 `https://jasonleex1995.github.io/projects/my-project/`가 됩니다.

### 2. 인덱스 목록에 등록
`data/projects.json`의 `projects` 배열 맨 위에 (최신이 위로):

```json
{
  "title": "My Project Title",
  "venue": "ICCV",
  "year": 2026,
  "url": "projects/my-project/",
  "description": "한 줄 요약.",
  "preview": { "video": "assets/projects/my-project.mp4", "image": "assets/projects/my-project.webp" }
}
```

- `title`: 프로젝트 제목
- `venue` / `year`: 학회·연도 (둘 다 생략 가능)
- `url`: 프로젝트 페이지 경로 (블로그 내부면 `projects/슬러그/`, 외부면 전체 URL도 가능)
- `description`: 카드에 보일 한 문장 설명 (생략 가능) — 쓰는 법은 아래 «4. 카드 설명 문구»
- `preview`: 카드 위쪽의 미리보기 (생략 가능 — 없으면 예전처럼 글자만 있는 카드). 아래 «3. 카드 미리보기»

저장 후 push하면 Projects 탭에 카드가 나타납니다. (목록이 비어 있으면 «New project pages will show up here as I publish them.» 문구가 보여요.)
`projects.html`의 `<meta name="description">`과 `og:description`(검색 결과·공유 카드에 뜨는 글)은 프로젝트 이름을 나열하니, 프로젝트를 더하거나 빼면 둘 다 고치세요.

### 3. 카드 미리보기 (2026-11-30부터)
설명만으로는 무엇을 하는 프로젝트인지 알기 어려워서, 카드 위쪽에 **16:9 미리보기**를 둡니다.
- **`video`** — 소리 없는 짧은 반복 영상(MP4, H.264). 카드가 화면에 보일 때만 재생되고, 화면 밖이면 멈춥니다.
- **`image`** — 같은 장면의 정지 이미지(WebP). 영상이 뜨기 전 첫 화면이자, «동작 줄이기»(prefers-reduced-motion)를 켠 사람에게는 영상 대신 이 이미지만 보입니다.
  `image`만 두면 정지 이미지 카드가 됩니다.
- 파일은 `assets/projects/<슬러그>.mp4` / `.webp`. **16:9**(960×540 또는 1280×720), 10초 안팎(8–12초), 영상 하나 **1MB 이하**를 목표로.
  카드는 데스크톱 3열에서 폭 320–390px, 휴대폰에서 335px쯤이라 1280 영상이 ¼–⅓로 줄어듭니다 — 읽혀야 할 글자는 1280 기준 **40px 이상**으로.
- 미리보기는 장식이라 스크린 리더에는 숨깁니다(제목·설명이 같은 내용을 말함). 미리보기를 눌러도 카드 링크로 갑니다.
- 페이지 위쪽 «Pause previews» 버튼이 영상을 모두 멈춥니다(스스로 시작해 5초 넘게 움직이는 내용은 멈출 수단이 있어야 함 — WCAG 2.2.2).
  고른 상태는 그 기기에 기억됩니다. 영상이 하나도 없으면(또는 동작 줄이기를 켜면) 버튼은 나오지 않습니다.
- **정지 이미지 = 영상의 첫 프레임**으로 맞추세요. 그래야 재생이 시작될 때 그림이 튀지 않습니다(보여 주고 싶은 장면에서 영상을 시작).

화면 녹화(예: `rec.mov`)에서 만들기 — 16:9로 잘라 960×540, 보통 색 범위(BT.709)로:
```bash
ffmpeg -ss 2 -t 9 -i rec.mov -vf "fps=30,scale=960:540:force_original_aspect_ratio=increase:flags=lanczos,crop=960:540,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" \
  -c:v libx264 -preset slow -crf 26 -x264-params colorprim=bt709:transfer=bt709:colormatrix=bt709 -color_range tv \
  -movflags +faststart -an assets/projects/my-project.mp4
ffmpeg -i assets/projects/my-project.mp4 -frames:v 1 still.png        # 첫 프레임
cwebp -q 85 still.png -o assets/projects/my-project.webp
```
- QR처럼 잔 무늬가 중요한 화면은 960 대신 1280×720으로(`960:540`을 `1280:720`으로 모두 바꿈).
- 거의 정지한 화면(그림이 몇 번만 바뀌는 영상)은 `-tune stillimage`를 더하면 더 작아집니다.
- 1MB를 넘으면 `-crf`를 1–2 올리거나 `-g 360`을 더해 보세요(키프레임 간격을 최대 12초로 — 반복 영상이라 키프레임이 적어도 됨. 장면이 바뀌는 곳에는 x264가 알아서 더 넣음).
- 지금 세 파일의 설정(위 명령에서 바꾼 것만): Dot QR `1280:720` `-tune stillimage -crf 24 -g 60` · PRISM WING `-crf 27 -g 60` · EXIF Frame `-crf 25 -g 360`.
  `-g 60`은 2초마다 키프레임이라 파일이 조금 커지지만 1MB 안이라 그대로 둠.

지금 세 개는 이렇게 만들었습니다 — 설명을 읽지 않아도 «무엇을 넣으면 무엇이 나오는지»가 보이게:
- **Dot QR** — 실제 페이지에 링크(`jasonleex1995.github.io`)를 치면 가운데에 **빈 흰 상자**가 있는 QR이 나오고, 31 × 31 그리드에 하트를 그리면
  그 상자의 같은 자리에 그대로 채워지는 장면을 캡처(상자 크기는 끝까지 그대로, 바깥 무늬만 따라 바뀜 — 2026-11-30 도구가 상자를 처음부터 비워 두게 바뀐 뒤 다시 찍음).
  링크 칸·그리드·QR을 한 화면에 크게 놓고, 끝에 «스캔하면 그 링크가 열림» 표시. 캡처한 QR(빈 상자·그리는 중·완성)은 도구의 자체 검사(✓ Reads back)와 macOS Vision 둘 다로 링크가 읽히는 것을 확인.
- **PRISM WING** — 배포된 게임의 셀프플레이 데모(`?demo&lang=en`, 영어 화면)에서 적 떼 → 레벨업 카드 → 보스전을 이어 붙임.
  데모는 시드가 고정이라 같은 순간이 다시 나옵니다 — 영상은 보스전 한가운데서 시작해서, 반복의 이음매가 한 장면 안에 들어갑니다.
- **EXIF Frame** — 갤러리 사진 두 장(EXIF Frame으로 만든 것): 사진 → 사진에서 읽은 **설정·날짜·카메라·렌즈**를 옆에 크게 →
  프레임이 열리면 그 값들이 흰 꼬리표처럼 날아가 **아래 띠의 제자리**에 내려앉음 → 띠를 화면 폭만큼 당겨 보여 줌(정지 이미지 = 이 장면).
  옆의 값은 그 프레임에 찍힌 글자 그대로 옮긴 것이고(순서도 띠와 같게: 왼쪽 위·아래, 오른쪽 위·아래), 내려앉는 순간 진짜 프레임의 글자로 바뀝니다
  (그 전까지는 띠의 글자를 흰 칸으로 가려 둠). 날아가는 글자는 EXIF Frame이 띠에 1순위로 쓰는 글꼴 Barlow.

### 4. 카드 설명 문구 (2026-11-30부터)
카드 설명은 여러 카드가 한 세트로 읽히도록 같은 틀로 씁니다. 지금 문구:

| 프로젝트 | `description` |
|---|---|
| Dot QR | Turn your link into a QR code with your own dot drawing in the middle. |
| PRISM WING | Survive till the end by upgrading your weapons and elements. |
| EXIF Frame | Frame your photo with its metadata: the camera, lens, settings, and date. |

- **영어 한 문장, 동사로 시작.** 먼저 이걸로 **무엇을 하는지**(목적), 그다음 **그 프로젝트만의 것**.
- **카드에서 3줄 안.** 글자 폭은 화면마다 다릅니다. 데스크톱에서는 3열이 시작되는 창 폭(약 1,070px)에서 270px쯤으로 가장 좁고(1,280px 이상 339px),
  휴대폰은 375px에서 285px, 320px에서 230px. 270px에서 3줄이면 영어로 100자 안팎입니다. 지금 문구(60–73자)는 320px 휴대폰 말고는 어디서나 2줄.
  줄이 어디서 바뀌는지 화면에서 확인하세요(목록이 두 줄로 갈라지지 않으면 더 좋음).
- **목록은 문장 끝에.** 목록 뒤에 말을 더 붙이면 어디까지가 목록인지 흐려집니다.
- **그 분야를 몰라도 아는 말로.** 예: arsenal 대신 weapons. elemental weaknesses 같은 게임 용어 대신 «upgrading your weapons and elements».
- **실제 동작과 어긋나지 않게.** 모든 경우에 맞는 말만 씁니다. 예: PRISM WING 보스의 몸통(코어)은 속성이 없어 약점이 없으므로
  «hit each enemy’s weakness»는 틀린 말이라 쓰지 않습니다.
- **이름과 같은 말로.** Dot QR이면 pixel이 아니라 dot (프로젝트 페이지도 dot이라고 부름).
- **모든 프로젝트에 해당하는 말은 카드에 쓰지 않습니다.** 예: Claude Code로 만들었다, 브라우저에서 돈다.
  이런 말은 페이지 맨 위 소개 한 줄(`projects.html`의 `.lead`)에 한 번만 씁니다 — 지금은 «Things I made for myself. They all run in the browser.»
- 자세한 설명은 각 프로젝트 페이지의 소개 문단 몫입니다 — 아래 «5».

### 5. 프로젝트 페이지 소개 문단 (2026-12-01부터)
각 프로젝트 페이지 맨 위 소개 문단(`<p class="lead">`)도 카드와 한 세트로 씁니다. 카드가 «무엇을 하는지» 한 문장이라면,
소개 문단은 그 페이지에서 바로 쓰거나 놀 수 있게 «어떻게»를 더한 것입니다. 지금 문구는 각 페이지의 `<p class="lead">`에 있습니다.
- **카드와 같은 사실, 같은 낱말.** 카드에 쓴 낱말(dot, weapons, elements, metadata …)을 그대로 쓰고, 카드와 어긋나는 말은 쓰지 않습니다.
- **쓰는 법부터, 짧은 문장 2–4개.** 도구는 무엇을 넣으면 무엇이 나오는지 순서대로, 게임은 목표와 조작 키.
- 카드 규칙의 «그 분야를 몰라도 아는 말로», «실제 동작과 어긋나지 않게», «목록은 문장 끝에»는 여기에도 그대로 적용됩니다.
- **모든 프로젝트에 해당하는 말은 쓰지 않습니다** (Claude Code로 만들었다 등). 다만 사진·링크를 다루는 도구는
  «Everything runs in your browser; nothing is uploaded.»로 끝냅니다 — 내 사진이나 링크가 밖으로 나가지 않는다는 것은 그 도구를 쓸지
  정하는 데 필요한 말이라서요(여기서 your는 «내 컴퓨터 안에서만»이라는 뜻이라 남김). 정말로 아무것도 보내지 않는지 확인하고 쓰세요(`fetch`·`XMLHttpRequest`·`sendBeacon` 없음).
- **`<meta name="description">`·`og:description`**(검색 결과·링크 미리보기에 뜨는 글)은 소개 문단을 160자 안쪽으로 줄인 것으로 맞춥니다(새 프로젝트 페이지는 `og:title`·`og:url`·`og:image`도 함께 채움).

## 미리보기
`projects.html`은 `data/projects.json`을 fetch로 읽으므로, 로컬에선 `file://`이 아니라 서버로 봐야 해요:
```bash
python3 -m http.server 8000   # http://localhost:8000/projects.html
```
카드 미리보기 영상은 로컬에선 **Chrome으로** 보세요 — Safari는 이 간이 서버에서 MP4를 재생하지 않습니다(부분 요청(Range)을 지원하지 않아서; 배포된 사이트에선 Safari도 재생됨).
개별 프로젝트 페이지는 **상대경로만 쓰면** 더블클릭(`file://`)으로도 열려요 — `_template`·`exif-frame`·`dot-qr`이 그렇습니다.
그래서 `_template`은 `../../styles.css` 형태를 씁니다. **이 규칙을 깨지 마세요** (루트 절대경로 `/styles.css`로 바꾸면
배포된 사이트에선 멀쩡한데 로컬 더블클릭에서만 무스타일로 깨집니다 — 알아채기 어려운 종류의 고장이에요).

> 예외: `prism-wing`은 게임을 iframe으로 물고 있습니다. 게임 자체는 **이 저장소에 없어요** —
> 자기 저장소([prism-wing](https://github.com/jasonleex1995/prism-wing))에서 `https://jasonleex1995.github.io/prism-wing/` 로
> 배포됩니다. 그래서 이 페이지는 `file://` 로 열어도 게임 칸이 뜹니다(인터넷 연결 필요).
