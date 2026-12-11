# Third-party components

ARM Workbench uses Qt 6.9.2, Qt for Python (PySide6 and Shiboken6 6.9.2), and Qt WebEngine. The bundled Qt for Python wheels identify LGPL 3.0 and GPL alternatives in their package metadata. Qt and Qt WebEngine components retain their upstream licenses. Qt WebEngine also includes Chromium and its third-party components.

- [Qt for Python licensing](https://doc.qt.io/qtforpython-6/licenses.html) and [PySide6 6.9.2 source](https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.9.2-src/)
- [Qt 6.9.2 source archives](https://download.qt.io/archive/qt/6.9/6.9.2/submodules/)
- [Qt WebEngine 6.9.2 source, including Chromium dependencies](https://download.qt.io/archive/qt/6.9/6.9.2/submodules/qtwebengine-everywhere-src-6.9.2.tar.xz) and [Qt WebEngine third-party notices](https://doc.qt.io/qt-6/qtwebengine-licensing.html)

The LGPL and GPL notices accompany this distribution. Build instructions are in the application source. The Mac builder takes a runtime dependency directory and uses the original Apple Silicon slices of universal binaries. To use an interface-compatible modified Qt build, provide its libraries and Python bindings in that dependency directory when rebuilding. The build script locally signs the resulting app.

The remaining Python packages carry their upstream notices and version metadata in the application's dependency directory. The included Python runtime carries its upstream license.
