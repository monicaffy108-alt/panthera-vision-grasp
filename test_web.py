"""最简 Web 测试：只启动 Flask，不加载机械臂/YOLO"""
from flask import Flask, jsonify, render_template_string

app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html>
<head><title>Test</title></head>
<body style="background:#111;color:#fff;font-family:sans-serif;padding:40px;">
<h1>✅ Web 服务器工作正常</h1>
<p>如果你能看到这个页面，说明 Flask 启动成功了。</p>
<p>接下来运行完整系统：<code>python main.py</code></p>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML)

@app.route('/api/test')
def test():
    return jsonify({'status': 'ok', 'message': '服务器正常运行'})

if __name__ == '__main__':
    print("🌐 测试服务器启动: http://localhost:8000")
    app.run(host='0.0.0.0', port=8000, debug=False)
