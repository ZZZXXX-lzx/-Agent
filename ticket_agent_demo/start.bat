@echo off
echo 正在安装依赖...
pip install -r requirements.txt
echo 正在启动服务...
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
pause
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple