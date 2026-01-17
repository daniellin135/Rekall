import { saveSetupAction } from "./actions";

export default function SetupPage() {
    return (
        <div className="min-h-screen bg-gradient-to-br from-blue-50 via-purple-50 to-pink-50 p-8 flex items-center justify-center">
            <div className="w-full max-w-2xl bg-white rounded-2xl shadow-2xl border border-gray-200 overflow-hidden">
                <div className="p-8 border-b border-gray-100">
                    <h1 className="text-3xl font-bold text-gray-900">Glasses setup</h1>
                    <p className="text-gray-600 mt-2">
                        Demo setup flow. When complete, you’ll be redirected to your account dashboard.
                    </p>
                </div>

                <form action={saveSetupAction} className="p-8 space-y-6">
                    <div>
                        <label className="block text-sm font-semibold text-gray-900 mb-2">
                            Device ID (demo)
                        </label>
                        <input
                            name="deviceId"
                            placeholder="e.g., RKL-A7F3-9B2E"
                            className="w-full px-4 py-3 border-2 border-gray-300 rounded-xl focus:outline-none focus:ring-4 focus:ring-blue-100 focus:border-blue-500"
                            required
                        />
                    </div>

                    <div>
                        <label className="block text-sm font-semibold text-gray-900 mb-2">
                            Gmail (calendar)
                        </label>
                        <input
                            name="gmail"
                            type="email"
                            placeholder="your.email@gmail.com"
                            className="w-full px-4 py-3 border-2 border-gray-300 rounded-xl focus:outline-none focus:ring-4 focus:ring-blue-100 focus:border-blue-500"
                            required
                        />
                    </div>

                    <div>
                        <label className="block text-sm font-semibold text-gray-900 mb-2">
                            Voice sample filename (demo)
                        </label>
                        <input
                            name="voiceSampleName"
                            placeholder="voice.wav"
                            className="w-full px-4 py-3 border-2 border-gray-300 rounded-xl focus:outline-none focus:ring-4 focus:ring-blue-100 focus:border-blue-500"
                            required
                        />
                    </div>

                    <div className="bg-blue-50 rounded-2xl p-5 border border-blue-200">
                        <label className="flex items-start gap-3 cursor-pointer">
                            <input
                                type="checkbox"
                                name="termsAccepted"
                                value="true"
                                required
                                className="mt-1 h-5 w-5"
                            />

                            <span className="text-gray-900 font-medium">
                                I agree to the Terms & Privacy Notice
                            </span>
                        </label>

                        {/* we store the checkbox as a hidden field so the server action can read it */}
                        <input type="hidden" name="termsAccepted" value="true" />
                        <p className="text-sm text-gray-600 mt-2">
                            (Demo: set to true automatically. In your wizard, set this from state.)
                        </p>
                    </div>

                    <button className="w-full rounded-xl px-6 py-3 font-semibold text-white bg-gradient-to-r from-blue-600 to-purple-600 hover:from-blue-700 hover:to-purple-700 transition">
                        Complete setup → Account
                    </button>
                </form>
            </div>
        </div>
    );
}
