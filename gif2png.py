import os
from PIL import Image

# 경로 설정
baseDir = os.path.dirname(os.path.abspath(__file__))
resultDir = os.path.join(baseDir, "result")

# result 폴더 없으면 생성
os.makedirs(resultDir, exist_ok=True)

# 현재 폴더에서 gif 찾기
for fileName in os.listdir(baseDir):
    if fileName.lower().endswith(".gif"):
        gifPath = os.path.join(baseDir, fileName)

        try:
            gif = Image.open(gifPath)

            # 마지막 프레임으로 이동
            gif.seek(gif.n_frames - 1)

            # RGBA로 변환 (투명도 문제 방지)
            lastFrame = gif.convert("RGBA")

            # 저장 파일명 (.gif → .png)
            outputName = os.path.splitext(fileName)[0] + ".png"
            outputPath = os.path.join(resultDir, outputName)

            lastFrame.save(outputPath)

            print(f"Saved: {outputPath}")

        except Exception as e:
            print(f"Error processing {fileName}: {e}")