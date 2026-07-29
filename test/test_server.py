from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route('/api/behavior_analysis/v1/result', methods=['POST'])
def receive_data():
    """接收 POST 请求并处理数据"""
    try:
        # 获取 JSON 数据
        if request.is_json:
            data = request.get_json()
            print(f"收到 JSON 数据: {data}")
            return jsonify({
                'status': 'success',
                'message': '数据接收成功',
                'received': data
            }), 200
        else:
            # 获取表单数据
            data = request.form.to_dict()
            print(f"收到表单数据: {data}")
            return jsonify({
                'status': 'success',
                'message': '数据接收成功',
                'received': data
            }), 200
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 400

@app.route('/api/upload', methods=['POST'])
def receive_file():
    """接收文件上传"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': '没有文件上传'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': '文件名为空'}), 400
        
        # 保存文件
        file.save(f"uploads/{file.filename}")
        
        return jsonify({
            'status': 'success',
            'message': '文件上传成功',
            'filename': file.filename
        }), 200
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

if __name__ == '__main__':
    # 调试模式，所有 IP 可访问
    app.run(host='0.0.0.0', port=5000, debug=True)